"""Continuous two-track training manifests for Streaming-Floor-Aware-ASR v2."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from itertools import groupby
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from lhotse import Recording
import numpy as np

STEP = 40
IGNORE = -100
TURN_IDS = {"backchannel": 0, "complete": 1, "incomplete": 2, "wait": 3}
SYMBOLS = [f"<{name}>" for name in TURN_IDS] + ["<seg>"]


class Excluded(ValueError):
    """An expected corpus filter, counted in the audit."""


def normalize_turn(raw):
    if not isinstance(raw, str):
        return None
    value = raw.strip().lower()
    match = re.fullmatch(r"<\|([a-z]+)\|>|<([a-z]+)>", value)
    if match:
        value = match[1] or match[2]
    return value if value in TURN_IDS else None


def activity_targets(info, frames):
    """Integrate piecewise constant source flags in integer ms, without interpolation."""
    flags = info.get("vadFlagPerFrmPerTrack")
    if flags is None or len(flags) == 0:
        return [[IGNORE, IGNORE] for _ in range(frames)], [IGNORE] * frames
    width = info["vadFrmLenInMs"]
    values = np.asarray(flags, dtype=float)
    if (type(width) is not int or width <= 0 or values.ndim != 2 or values.shape[1] != 2
            or not np.all(np.isnan(values) | (values == 0) | (values == 1))):
        raise ValueError("expected binary VAD [frame, channel] and positive integer stride")
    # An extra unknown row covers any missing tail, even a partial output frame.
    values = np.vstack([values, [np.nan, np.nan]])
    ticks = np.arange(frames + 1) * STEP
    index, remainder = np.divmod(ticks, width)
    index = np.minimum(index, len(values) - 1)

    def integrate(signal):
        prefix = np.vstack([[0, 0], np.cumsum(signal, axis=0)]) * width
        return np.diff(prefix[index] + signal[index] * remainder[:, None], axis=0)

    active = integrate(np.nan_to_num(values).astype(np.int64))
    missing = integrate(np.isnan(values)) > 0
    missing[ticks[1:] > (len(values) - 1) * width] = True
    vad = np.where(missing, IGNORE, active / STEP)
    vap = np.full(frames, IGNORE, dtype=int)
    if frames > 50:
        # Frame k is visible at (k+1)*40. Future starts with row k+1.
        starts = np.arange(1, frames - 49)
        prefix = np.vstack([[0, 0], np.cumsum(active, axis=0)])
        invalid = np.r_[0, np.cumsum(missing.any(axis=1))]
        codes = np.zeros_like(starts)
        for channel in range(2):
            for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 50)):
                duration = prefix[starts + hi, channel] - prefix[starts + lo, channel]
                codes = codes * 2 + (duration * 2 > (hi - lo) * STEP)
        valid = invalid[starts + 50] == invalid[starts]
        vap[starts[valid] - 1] = codes[valid]
    return vad.tolist(), vap.tolist()


def parse_segments(info, duplex, duration_ms):
    speakers = [set(), set()]
    tracks = [[], []]
    if duplex:
        if len(info["asr"]) != 2:
            raise Excluded("invalid_asr_track_count")
        rows = ((c, s) for c, lane in enumerate(info["asr"]) for s in lane)
    else:
        rows = ((s.get("channelIndex"), s) for s in info["instances"])
    seen = set()
    for i, (c, raw) in enumerate(rows):
        if raw.get("sensitiveRedacted") or raw.get("privacyFlag"):
            raise Excluded("redacted_session")
        if type(c) is not int or c not in (0, 1):
            raise ValueError("invalid channel")
        if duplex:
            start, end = raw["startInMs"], raw["endInMs"]
            text = raw.get("txt", (raw.get("labels") or {}).get("txt", ""))
            state = raw.get("state")
            if (raw.get("speaker") or {}).get("numSpeakers", 1) > 1:
                raise Excluded("multiple_speakers")
        else:
            start, end = raw["start"] * 1000, raw["end"] * 1000
            text = raw.get("text", "")
            attrs = raw.get("attributes") or {}
            state = attrs.get("turn")
            speaker = (attrs.get("speaker") or "").strip()
            if speaker and speaker.lower() != "unknown":
                speakers[c].add(speaker)
        start, end = round(start), round(end)
        if not 0 <= start < end <= duration_ms + 30:
            raise Excluded("invalid_segment_time")
        clipped = end > duration_ms
        end = min(end, duration_ms)
        if start >= end:
            raise Excluded("empty_segment")
        key = raw.get("id", i)
        if (c, key) in seen:
            raise ValueError("duplicate segment id")
        seen.add((c, key))
        plain = re.sub(r"<[^>]*>", "", text).strip()
        reliable = not clipped and raw.get("boundary_reliable", True) and bool(plain)
        turn = normalize_turn(state) if reliable else None
        marker = f"<{turn or 'seg'}>" if reliable else ""
        tracks[c].append(dict(channel="AB"[c], start_ms=start, end_ms=end,
                              text=plain, marker=marker, turn=turn, raw_turn=state,
                              turn_id=TURN_IDS.get(turn, IGNORE), raw=raw))
    if not duplex:
        if any(len(s) > 1 for s in speakers):
            raise Excluded("multiple_speakers")
        if not all(speakers) or speakers[0] == speakers[1]:
            raise Excluded("unconfirmed_dyad")
    for lane in tracks:
        lane.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    return tracks


def build_targets(tracks, frames, delay_ms):
    boundary = [[0, 0] for _ in range(frames)]
    turns = [[IGNORE, IGNORE] for _ in range(frames)]
    collisions, outside = [], 0
    for c, lane in enumerate(tracks):
        occupied = set()
        for seg in lane:
            k = (seg["end_ms"] + delay_ms - 1) // STEP
            if k >= frames:
                outside += 1
                continue
            if k in occupied:
                collisions.append([k, c])
                boundary[k][c] = turns[k][c] = IGNORE
            else:
                occupied.add(k)
                boundary[k][c] = 1 if seg["marker"] else IGNORE
                turns[k][c] = seg["turn_id"]
    return dict(boundary=boundary, turn_ids=turns, collisions=collisions,
                out_of_range=outside)


def reference_events(tracks):
    holder = None
    events = []
    ordered = sorted(tracks[0] + tracks[1], key=lambda s: s["end_ms"])
    for end, group in groupby(ordered, key=lambda s: s["end_ms"]):
        group = list(group)
        main = {s["channel"] for s in group if s["turn"] in ("complete", "incomplete", "wait")}
        if main:
            holder = next(iter(main)) if len(main) == 1 else None
        for s in group:
            kind = ("unresolved" if s["turn"] is None else
                    "feedback" if s["turn"] == "backchannel" else "main")
            events.append(dict(channel=s["channel"], end_ms=end, turn=s["turn"],
                               kind=kind, main_text=s["text"] if kind == "main" else "",
                               floor_holder=holder, conflict=len(main) > 1))
    return events


def prepare_session(path, root, group, sampling_rate=16000, delay_ms=0, recording=None):
    if delay_ms < 0:
        raise ValueError("delay must be nonnegative")
    session = path.relative_to(root).with_suffix("").as_posix()
    if recording is None:
        wav = path.with_suffix(".wav")
        recording = Recording.from_file(wav.resolve(), recording_id=session)
    if recording.channel_ids != [0, 1]:
        raise Excluded("not_stereo")
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    info = obj.get("wavInfo", obj)
    duplex = "asr" in info
    if (info.get("nTrack", 2) != 2 or info.get("fs", recording.sampling_rate) != recording.sampling_rate
            or abs(info.get("timeLenInSec", recording.duration) - recording.duration) > 0.03):
        raise Excluded("audio_metadata_mismatch")
    if sampling_rate:
        recording = recording.resample(sampling_rate)
    duration = round(recording.duration * 1000)
    frames = duration // STEP
    tracks = parse_segments(info, duplex, duration)
    vad, vap = activity_targets(info, frames)
    return dict(session_id=session, conversation_id=group,
                corpus="DuplexConv" if duplex else "SmoothConv",
                recording=recording.to_dict(), duration_ms=duration, tracks=tracks,
                asr_targets=["".join(s["text"] + s["marker"] for s in lane) for lane in tracks],
                events=reference_events(tracks), frame_ms=STEP, delay_ms=delay_ms,
                vad=vad, vap=vap, **build_targets(tracks, frames, delay_ms))


def update_stats(stats, session):
    stats["sessions"] += 1
    stats["duration_ms"] += session["duration_ms"]
    stats["collisions"] += len(session["collisions"])
    stats["out_of_range"] += session["out_of_range"]
    stats["frames"] += len(session["vad"])
    stats["vap_valid"] += sum(v != IGNORE for v in session["vap"])
    for a, b in session["vad"]:
        if IGNORE not in (a, b):
            stats["vad_valid"] += 1
            stats["both_active_frames"] += int(a > .5 and b > .5)
            stats["both_silent_frames"] += int(a == b == 0)
            stats["A_active_ms"] += round(a * STEP)
            stats["B_active_ms"] += round(b * STEP)
    for lane in session["tracks"]:
        for s in lane:
            stats["segments"] += 1
            stats[s["turn"] or "masked"] += 1
            length = s["end_ms"] - s["start_ms"]
            stats["segment_ms"] += length
            if s["turn"] == "backchannel":
                stats[f"feedback_{length // 200 * 200}ms_bin"] += 1
            stats["unknown_speaker"] += (s["raw"].get("attributes") or {}).get("speaker") == "unknown"


def write_sessions(root, output, paths, splits, group_id, rate, delay, overwrite, recordings=None):
    """Keep at most one session in memory. Publish only after successful parsing."""
    if delay < 0:
        raise ValueError("delay must be nonnegative")
    names = {s: f"sessions_{s}.jsonl.gz" for s in ("train", "dev", "test")}
    outputs = [*names.values(), "session_summary.json", "session_train.txt"]
    if not overwrite and any((output / name).exists() for name in outputs):
        raise FileExistsError("session outputs exist, use --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    stats, excluded, states = defaultdict(Counter), defaultdict(list), defaultdict(Counter)
    with TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        with ExitStack() as stack:
            streams = {s: stack.enter_context(gzip.open(tmp / name, "wt", encoding="utf-8"))
                       for s, name in names.items()}
            text = stack.enter_context((tmp / "session_train.txt").open("w", encoding="utf-8"))
            for path in paths:
                group = group_id(path.stem)
                split = splits[group]
                try:
                    if recordings is not None and path not in recordings:
                        raise Excluded("missing_audio")
                    recording = recordings[path] if recordings is not None else None
                    session = prepare_session(path, root, group, rate, delay, recording)
                except Excluded as exc:
                    excluded[str(exc)].append(path.relative_to(root).as_posix())
                    continue
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                corpus = session["corpus"]
                scene = path.parent.name
                update_stats(stats[f"{split}/{corpus}/{scene}"], session)
                for lane in session["tracks"]:
                    for seg in lane:
                        states[corpus][json.dumps(seg["raw_turn"], ensure_ascii=False)] += 1
                        if split == "train" and seg["text"]:
                            target = seg["text"] + seg["marker"]
                            text.write(" ".join(target.split()) + "\n")
                streams[split].write(json.dumps(session, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary = dict(version=2, turn_ids=TURN_IDS, symbols=SYMBOLS, ignore_index=IGNORE,
                       frame_ms=STEP, delay_ms=delay, splits=splits, raw_turns=states,
                       statistics=stats, excluded=excluded)
        (tmp / "session_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        for name in outputs:
            (tmp / name).replace(output / name)
    return summary
