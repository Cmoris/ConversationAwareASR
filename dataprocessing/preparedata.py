"""Prepare SmoothConv cuts and manifests without extracting features.

Each annotation produces one cut with one target supervision. Multichannel cuts
keep all synchronized channels. Empty transcripts are retained for event tasks.
Every utterance has a fixed-length speech_event_labels vector using the global
class order in speech_event_labels.json, shared by train/dev/test.
Turn labels use the fixed TURN_CLASSES order, written to turn_labels.json. Missing turn
annotations have turn_label_id=-100 and an all-zero turn_labels vector.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import gzip
import json
import logging
import math
from pathlib import Path
import random
import re
import tempfile

from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
from lhotse.cut import MonoCut, MultiCut
from lhotse.qa import validate_recordings_and_supervisions

if __package__:
    from . import annotate_vad_vap
else:
    import annotate_vad_vap


def save_manifest(manifest, path):
    """Write portable JSONL, including on Windows with a GBK locale.

    ASCII escapes preserve Unicode exactly and also support Lhotse versions
    that read compressed manifests with the platform's default encoding.
    """
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for item in manifest.to_dicts():
            stream.write(json.dumps(item, ensure_ascii=True) + "\n")


def conversation_id(stem):
    """Keep different _seg... exports of one source together across folders."""
    return re.split(r"_seg(?=\d)", stem, maxsplit=1)[0]


def split_conversations(group_ids, dev_ratio=0.1, test_ratio=0.1, seed=42):
    if not (0 <= dev_ratio < 1 and 0 <= test_ratio < 1
            and dev_ratio + test_ratio < 1):
        raise ValueError("dev/test ratios must be nonnegative and sum to less than 1")
    groups = sorted(set(group_ids))
    random.Random(seed).shuffle(groups)
    n_dev, n_test = int(len(groups) * dev_ratio), int(len(groups) * test_ratio)
    want_dev, want_test = int(dev_ratio > 0), int(test_ratio > 0)
    if len(groups) >= 1 + want_dev + want_test:
        n_dev = min(max(n_dev, want_dev), len(groups) - 1 - want_test)
        n_test = min(max(n_test, want_test), len(groups) - 1 - n_dev)
    return {g: "dev" if i < n_dev else "test" if i < n_dev + n_test else "train"
            for i, g in enumerate(groups)}


# Fixed so that every dataset and split shares the same turn head layout.
TURN_CLASSES = ("backchannel", "complete", "incomplete", "wait")
SUBSTANTIVE_TURNS = {"complete", "incomplete", "wait"}
# Each segment in a lane transcript ends with its turn tag, or <seg> if unlabelled.
SEGMENT_TAG = "<seg>"
LANE_TAGS = tuple(f"<{turn}>" for turn in TURN_CLASSES) + (SEGMENT_TAG,)


def lane_piece(text, turn, asr_valid):
    """Lane transcript piece of one segment, or None if it carries no ASR or turn target."""
    if not asr_valid and turn is None:
        return None
    return " ".join(text.split()) + (f"<{turn}>" if turn in TURN_CLASSES else SEGMENT_TAG)


def floor_event_type(turn):
    """main: enters the main transcript; feedback: backchannel; unresolved: unknown."""
    if turn in SUBSTANTIVE_TURNS:
        return "main"
    if turn == "backchannel":
        return "feedback"
    return "unresolved"


def assign_floor(supervisions, cuts):
    """Attach the floor holder after each segment-end event (design v2, section 2).

    Events are processed in end-time order. Substantive turns hand the floor to
    their channel; backchannel and unknown turns keep the previous holder.
    Events ending at the same millisecond are reduced once: a single substantive
    channel wins, two substantive channels yield a conflict with holder None.
    """
    order = sorted(range(len(supervisions)),
                   key=lambda i: (round(supervisions[i].end * 1000), supervisions[i].channel))
    holder, k = None, 0
    while k < len(order):
        end_ms = round(supervisions[order[k]].end * 1000)
        group = []
        while k < len(order) and round(supervisions[order[k]].end * 1000) == end_ms:
            group.append(order[k])
            k += 1
        before = holder
        channels = {supervisions[i].channel for i in group
                    if supervisions[i].custom["turn"] in SUBSTANTIVE_TURNS}
        conflict = len(channels) > 1
        if len(channels) == 1:
            holder = channels.pop()
        elif conflict:
            holder = None
        for i in group:
            values = {
                "floor_holder_before": before,
                "floor_holder": holder,
                "floor_event": floor_event_type(supervisions[i].custom["turn"]),
                "floor_conflict": conflict,
            }
            # Cut supervisions share this dict; cut.custom is a separate copy.
            supervisions[i].custom.update(values)
            cuts[i].custom.update(values)
    return supervisions, cuts


def prepare_recording(annotation_path, data_dir, cut_mode="multichannel",
                      sampling_rate=16000, text_mode="plain", dataset_format="smoothconv",
                      wav_index=None):
    """Return recording-relative supervisions and cuts with local supervisions."""
    if dataset_format == "duplexconv":
        recording, supervisions, cuts = prepare_duplex_recording(
            annotation_path, data_dir, sampling_rate=sampling_rate,
            text_mode=text_mode, wav_index=wav_index)
        assign_floor(supervisions, cuts)
        return recording, supervisions, cuts
    if dataset_format != "smoothconv":
        raise ValueError(f"Unsupported dataset format: {dataset_format}")
    annotation_path, data_dir = Path(annotation_path), Path(data_dir)
    wav_path = annotation_path.with_suffix(".wav")
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing WAV for {annotation_path}")
    if cut_mode not in ("multichannel", "target"):
        raise ValueError(f"Unsupported cut mode: {cut_mode}")
    if text_mode not in ("plain", "raw"):
        raise ValueError(f"Unsupported text mode: {text_mode}")
    relative = annotation_path.relative_to(data_dir).with_suffix("").as_posix()
    group = conversation_id(annotation_path.stem)
    recording = Recording.from_file(wav_path.resolve(), recording_id=relative)
    # Record a lazy transform: source audio is never rewritten here.
    if sampling_rate:
        recording = recording.resample(sampling_rate)
    with annotation_path.open(encoding="utf-8") as stream:
        annotation = json.load(stream)
    if not isinstance(annotation.get("instances"), list):
        raise ValueError(f"{annotation_path}: expected an instances list")
    supervisions, cuts, seen = [], [], set()
    for index, segment in enumerate(annotation["instances"]):
        # Redacted intervals have timing only, with no training annotation.
        if segment.get("sensitiveRedacted") is True:
            continue
        try:
            original_id = segment["id"]
            if not isinstance(original_id, str) or not original_id:
                raise ValueError("id must be a nonempty string")
            if original_id in seen:
                raise ValueError(f"duplicate annotation id: {original_id}")
            seen.add(original_id)
            channel = segment["channelIndex"]
            if type(channel) is not int or channel not in recording.channel_ids:
                raise ValueError(f"invalid channelIndex: {channel}")
            start, end = float(segment["start"]), float(segment["end"])
            if not (math.isfinite(start) and math.isfinite(end)
                    and 0 <= start < end <= recording.duration + 0.03):
                raise ValueError(f"invalid time bounds: {start}, {end}")
            start = round(start * recording.sampling_rate) / recording.sampling_rate
            end = min(round(end * recording.sampling_rate) / recording.sampling_rate,
                      recording.duration)
            if end <= start:
                raise ValueError("segment is empty after sample alignment")
            raw_text = segment.get("text", "")
            if not isinstance(raw_text, str):
                raise ValueError("text must be a string")
            attributes = segment.get("attributes", {})
            if not isinstance(attributes, dict):
                raise ValueError("attributes must be an object")
            events = attributes.get("speech event", [])
            if not isinstance(events, list) or any(not isinstance(e, str) for e in events):
                raise ValueError("speech event must be a list of strings")
            turn = attributes.get("turn")
            # Two SmoothConv annotations encode an absent turn as [] instead
            # of omitting the field. Preserve it in attributes but mask the task.
            if isinstance(turn, list) and not turn:
                turn = None
            if turn is not None and not isinstance(turn, str):
                raise ValueError("turn must be a string or null")
            turn = turn.strip() if turn else None
            turn = turn or None
            plain_text = re.sub(r"<[^>]*>", "", raw_text).strip()
            custom = {
                "annotation_id": original_id, "conversation_id": group,
                "target_channel": channel, "raw_text": raw_text,
                "speech_events": list(dict.fromkeys(events)),
                "event_labels_present": "speech event" in attributes,
                "turn": turn, "turn_label_present": turn is not None,
                "asr_valid": bool(plain_text), "attributes": attributes,
            }
            speaker = attributes.get("speaker")
            supervision = SupervisionSegment(
                id=f"{relative}/{original_id}", recording_id=recording.id,
                start=start, duration=end - start, channel=channel,
                text=plain_text if text_mode == "plain" else raw_text,
                language="Chinese", speaker=f"{group}/{speaker}" if speaker else None,
                custom=custom,
            )
            supervisions.append(supervision)
            channels = sorted(recording.channel_ids)
            multi = cut_mode == "multichannel" and len(channels) > 1
            cut_type = MultiCut if multi else MonoCut
            cuts.append(cut_type(
                id=supervision.id, start=start, duration=end - start,
                channel=channels if multi else channel, recording=recording,
                supervisions=[replace(supervision, start=0.0)], custom=dict(custom),
            ))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{annotation_path}: instance {index}: {error}") from error
    assign_floor(supervisions, cuts)
    return recording, supervisions, cuts


def _duplex_wav_path(annotation_path, data_dir, wav_index=None):
    """Resolve one DuplexConv JSON to its same-stem WAV below audios/."""
    stem = annotation_path.stem
    try:
        category = annotation_path.relative_to(data_dir).parts[0]
    except ValueError:
        category = None
    if wav_index is not None:
        key = (category, stem)
        if key in wav_index:
            return wav_index[key]
        if stem in wav_index:
            return wav_index[stem]
    audio_root = annotation_path.parent.parent / "audios"
    matches = sorted(audio_root.glob(f"**/{stem}.wav"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one WAV for {annotation_path}, found {len(matches)}")
    return matches[0]


def prepare_duplex_recording(annotation_path, data_dir, sampling_rate=16000,
                             text_mode="raw", wav_index=None):
    """Convert one DuplexConv JSON with two tracks into a 2-channel recording."""
    annotation_path, data_dir = Path(annotation_path), Path(data_dir)
    wav_path = _duplex_wav_path(annotation_path, data_dir, wav_index)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing WAV for {annotation_path}: {wav_path}")

    relative = annotation_path.relative_to(data_dir).with_suffix("").as_posix()
    parts = annotation_path.relative_to(data_dir).parts
    category = parts[0] if parts else ""
    group = f"{category}/{annotation_path.stem}"
    recording = Recording.from_file(wav_path.resolve(), recording_id=relative)
    if sampling_rate:
        recording = recording.resample(sampling_rate)

    with annotation_path.open(encoding="utf-8") as stream:
        annotation = json.load(stream)
    if annotation.get("nTrack") != 2:
        raise ValueError(f"{annotation_path}: expected nTrack=2")
    lanes = annotation.get("asr")
    if not isinstance(lanes, list) or len(lanes) != 2:
        raise ValueError(f"{annotation_path}: expected two ASR tracks")
    if recording.num_channels != 2:
        raise ValueError(
            f"{annotation_path}: WAV has {recording.num_channels} channels, expected 2")

    diarization = annotate_vad_vap.duplex_speaker_tracks(annotation)

    def speaker_ids(segments):
        return {value.strip() for segment in segments
                if isinstance(segment, dict) and isinstance(value := segment.get("speaker"), str)
                and value.strip() and value.strip().lower() != "unknown"}

    supervisions, cuts = [], []
    seen = set()
    for channel, lane in enumerate(lanes):
        if not isinstance(lane, list):
            raise ValueError(f"{annotation_path}: ASR track {channel} must be a list")
        if not all(isinstance(segment, dict) for segment in lane):
            raise ValueError(f"{annotation_path}: invalid track {channel} segment")
        recording_speakers = speaker_ids(diarization.get(channel, []))
        speakers = recording_speakers
        if not recording_speakers:
            speakers = speaker_ids(
                item for segment in lane if isinstance(local := segment.get("speaker"), dict)
                for item in local.get("segments") or []
            )
        if len(speakers) > 1:
            # A lane containing multiple identified speakers is ineligible for dyadic ASR.
            speaker = None
        else:
            speaker = next(iter(speakers), f"lane_{channel}")
            if speakers and not recording_speakers:
                speaker = f"lane_{channel}/{speaker}"
        for index, segment in enumerate(lane):
            if segment.get("sensitiveRedacted") is True:
                continue
            try:
                start_ms = float(segment["startInMs"])
                end_ms = float(segment["endInMs"])
                start = start_ms / 1000.0
                end = end_ms / 1000.0
                if not (math.isfinite(start) and math.isfinite(end)
                        and 0 <= start < end <= recording.duration + 0.03):
                    raise ValueError(f"invalid time bounds: {start}, {end}")
                start = round(start * recording.sampling_rate) / recording.sampling_rate
                end = min(round(end * recording.sampling_rate) / recording.sampling_rate,
                          recording.duration)
                if end <= start:
                    raise ValueError("segment is empty after sample alignment")

                labels = segment.get("labels", {})
                if not isinstance(labels, dict):
                    raise ValueError("labels must be an object")
                raw_text = labels.get("txt", "")
                if not isinstance(raw_text, str):
                    raise ValueError("txt must be a string")
                plain_text = re.sub(r"<[^>]*>", "", raw_text).strip()

                state = segment.get("state")
                turn = None
                if isinstance(state, str):
                    match = re.fullmatch(r"<\|([^|]+)\|>", state.strip())
                    if match:
                        turn = match.group(1).strip() or None

                paralinguistic = labels.get("paralinguistic")
                events = []
                if isinstance(paralinguistic, str) and paralinguistic not in ("", "无"):
                    events = [paralinguistic]

                annotation_id = f"{channel}:{index}"
                if annotation_id in seen:
                    raise ValueError(f"duplicate annotation id: {annotation_id}")
                seen.add(annotation_id)
                attributes = {
                    "speaker": speaker,
                    "turn": turn,
                    "speech event": events,
                    "duplex_track": channel,
                }
                custom = {
                    "annotation_id": annotation_id,
                    "conversation_id": group,
                    "target_channel": channel,
                    "raw_text": raw_text,
                    "speech_events": events,
                    "event_labels_present": bool(events),
                    "turn": turn,
                    "turn_label_present": turn is not None,
                    "asr_valid": bool(plain_text),
                    "attributes": attributes,
                }
                supervision = SupervisionSegment(
                    id=f"{relative}/{annotation_id}", recording_id=recording.id,
                    start=start, duration=end - start, channel=channel,
                    text=plain_text if text_mode == "plain" else raw_text,
                    language=segment.get("LID", "Chinese") or "Chinese",
                    speaker=f"{group}/{speaker}" if speaker else None, custom=custom,
                )
                supervisions.append(supervision)
                channels = sorted(recording.channel_ids)
                cut_type = MultiCut
                cuts.append(cut_type(
                    id=supervision.id, start=start, duration=end - start,
                    channel=channels, recording=recording,
                    supervisions=[replace(supervision, start=0.0)], custom=dict(custom),
                ))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{annotation_path}: track {channel} segment {index}: {error}") from error
    return recording, supervisions, cuts


def prepare_dataset(data_dir, output_dir, cut_mode="multichannel", sampling_rate=16000,
                    text_mode="plain", dev_ratio=0.1, test_ratio=0.1, seed=42,
                    overwrite=False, dataset_format="smoothconv",
                    assume_annotated_gaps_silent=False, refine_vad_with_silero=False):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if dataset_format not in ("smoothconv", "duplexconv"):
        raise ValueError(f"Unsupported dataset format: {dataset_format}")
    if assume_annotated_gaps_silent and refine_vad_with_silero:
        raise ValueError("Choose either the annotated gaps option or Silero refinement")
    if not data_dir.is_dir():
        raise NotADirectoryError(data_dir)
    if dataset_format == "duplexconv":
        candidates = sorted(data_dir.rglob("*/json/*.json"))
        annotations = []
        skipped_non_duplex = 0
        for path in candidates:
            try:
                with path.open(encoding="utf-8") as stream:
                    if json.load(stream).get("nTrack") == 2:
                        annotations.append(path)
                    else:
                        skipped_non_duplex += 1
            except (json.JSONDecodeError, OSError):
                skipped_non_duplex += 1
        if skipped_non_duplex:
            logging.info("Skipped %d non-duplex or unreadable DuplexConv annotations",
                         skipped_non_duplex)
    else:
        annotations = sorted(data_dir.rglob("*.json"))

    if not annotations:
        raise ValueError(f"No JSON annotations found in {data_dir}")

    wav_index = None
    if dataset_format == "duplexconv":
        wav_index = {}
        for wav in data_dir.rglob("*/audios/**/*.wav"):
            wav_index.setdefault(wav.stem, wav)
            try:
                category = wav.relative_to(data_dir).parts[0]
            except ValueError:
                category = None
            wav_index.setdefault((category, wav.stem), wav)

    if dataset_format == "duplexconv":
        def conversation_key(path):
            parts = path.relative_to(data_dir).parts
            category = parts[0] if parts else ""
            return f"{category}/{path.stem}"
    else:
        conversation_key = lambda path: conversation_id(path.stem)

    splits = split_conversations(
        (conversation_key(p) for p in annotations), dev_ratio, test_ratio, seed)
    split_names = ("train", "dev", "test")
    manifest_kinds = ("recordings", "supervisions", "cuts", "vad")
    filenames = [f"{'smoothconv_cuts' if kind == 'cuts' else kind}_{split}.jsonl.gz"
                 for split in split_names for kind in manifest_kinds]
    filenames += ["speech_event_labels.json", "turn_labels.json", "prepare_summary.json"]
    existing = [str(output_dir / name) for name in filenames if (output_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Outputs already exist; use --overwrite: {existing}")
    detector = annotate_vad_vap.SileroDetector() if refine_vad_with_silero else None
    stats_acc = {s: Counter() for s in split_names}
    event_counts, channel_counts, turn_counts = Counter(), Counter(), Counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    def dump(stream, item):
        stream.write(json.dumps(item, ensure_ascii=True) + "\n")

    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        staging = Path(staging)
        # Pass 1: write unlabeled manifests per recording to keep memory flat.
        with ExitStack() as stack:
            raw = {
                (s, kind): stack.enter_context(gzip.open(
                    staging / f"{kind}_{s}.jsonl.gz", "wt", encoding="utf-8"))
                for s in split_names for kind in manifest_kinds
            }
            for index, path in enumerate(annotations, 1):
                recording, supervisions, cuts = prepare_recording(
                    path, data_dir, cut_mode, sampling_rate, text_mode,
                    dataset_format=dataset_format, wav_index=wav_index)
                if not supervisions:
                    # Lhotse validation fails on an empty set; nothing to train on.
                    logging.warning("Skipping %s: no usable segments", path)
                    continue
                # Silero refinement loads audio after manifest validation.
                validate_recordings_and_supervisions(
                    RecordingSet.from_recordings([recording]),
                    SupervisionSet.from_segments(supervisions))
                split = splits[conversation_key(path)]
                if sorted(recording.channel_ids) == [0, 1]:
                    activity = annotate_vad_vap.annotate_recording(
                        recording, path, assume_annotated_gaps_silent, detector, dataset_format)
                    dump(raw[split, "vad"], {"recording_id": recording.id,
                                            "num_samples": recording.num_samples,
                                            "sample_rate": recording.sampling_rate,
                                            "vad_100hz": activity.vad.tolist()})
                    for cut in cuts:
                        start_sample = round(cut.start * recording.sampling_rate)
                        frame_labels = activity.for_cut(start_sample, cut.num_samples)
                        cut.custom.update(frame_labels)
                        vap = frame_labels["vap_25hz"]
                        stats_acc[split]["vap_steps"] += len(vap)
                        stats_acc[split]["valid_vap_steps"] += len(vap) - vap.count(
                            annotate_vad_vap.IGNORE)
                    stats_acc[split]["vad_recordings"] += 1
                dump(raw[split, "recordings"], recording.to_dict())
                for supervision in supervisions:
                    dump(raw[split, "supervisions"], supervision.to_dict())
                for cut in cuts:
                    dump(raw[split, "cuts"], cut.to_dict())
                acc = stats_acc[split]
                acc["recordings"] += 1
                acc["cuts"] += len(cuts)
                acc["seconds"] += recording.duration
                acc["asr_valid_cuts"] += sum(c.custom["asr_valid"] for c in cuts)
                acc["turn_labeled_cuts"] += sum(c.custom["turn_label_present"] for c in cuts)
                acc["floor_labeled_cuts"] += sum(c.custom["floor_holder"] is not None for c in cuts)
                acc["floor_conflict_cuts"] += sum(c.custom["floor_conflict"] for c in cuts)
                channel_counts[recording.num_channels] += 1
                for supervision in supervisions:
                    event_counts.update(supervision.custom["speech_events"])
                    if supervision.custom["turn_label_present"]:
                        if supervision.custom["turn"] not in TURN_CLASSES:
                            raise ValueError(f"{path}: unknown turn "
                                             f"{supervision.custom['turn']!r}")
                        turn_counts[supervision.custom["turn"]] += 1
                if index % 100 == 0:
                    logging.info("Read %d/%d recordings", index, len(annotations))

        # Fix a single class order across every split before serializing utterances.
        # An utterance may have multiple positive classes. Missing annotations are
        # distinguished from an explicitly empty list by event_labels_present.
        labels = {label: i for i, label in enumerate(sorted(event_counts))}
        turn_label_ids = {label: i for i, label in enumerate(TURN_CLASSES)}

        def add_targets(custom):
            vector = [0] * len(labels)
            for event in custom["speech_events"]:
                vector[labels[event]] = 1
            turn_id = turn_label_ids.get(custom["turn"], -100)
            turn_vector = [0] * len(turn_label_ids)
            if turn_id != -100:
                turn_vector[turn_id] = 1
            custom["speech_event_labels"] = vector
            custom["turn_label_id"] = turn_id
            custom["turn_labels"] = turn_vector
            # Absolute physical channel of the floor holder; -100 when unknown.
            holder = custom["floor_holder"]
            custom["floor_label_id"] = holder if holder is not None else -100

        # Pass 2: stream back, attach numeric targets, and write final manifests.
        for split in split_names:
            final = {"recordings": "recordings", "supervisions": "supervisions",
                     "cuts": "smoothconv_cuts"}
            Path(staging / f"recordings_{split}.jsonl.gz").replace(
                output_dir / f"recordings_{split}.jsonl.gz")
            (staging / f"vad_{split}.jsonl.gz").replace(output_dir / f"vad_{split}.jsonl.gz")
            for kind in ("supervisions", "cuts"):
                with gzip.open(staging / f"{kind}_{split}.jsonl.gz", "rt",
                               encoding="utf-8") as src, \
                        gzip.open(output_dir / f"{final[kind]}_{split}.jsonl.gz", "wt",
                                  encoding="utf-8") as dst:
                    for line in src:
                        item = json.loads(line)
                        add_targets(item["custom"])
                        if kind == "cuts":
                            # Cut-relative supervisions also carry the same targets.
                            for sup in item["supervisions"]:
                                add_targets(sup["custom"])
                        dump(dst, item)

    summary = {
        "dataset_format": dataset_format,
        "skipped_non_duplex": skipped_non_duplex if dataset_format == "duplexconv" else 0,
        "data_dir": str(data_dir), "cut_mode": cut_mode, "sampling_rate": sampling_rate,
        "text_mode": text_mode, "seed": seed, "dev_ratio": dev_ratio, "test_ratio": test_ratio,
        "recordings_by_channel_count": dict(channel_counts),
        "num_speech_event_classes": len(labels),
        "speech_event_class_names": list(labels),
        "num_turn_classes": len(turn_label_ids),
        "turn_class_names": list(turn_label_ids),
        "turn_counts": dict(sorted(turn_counts.items())),
        "turn_ignore_index": -100,
        "speech_event_counts": dict(sorted(event_counts.items())), "splits": {},
    }
    summary["activity_label_mode"] = (
        "duplexconv_native_or_segments" if dataset_format == "duplexconv" else
        "annotated_gaps_silent" if assume_annotated_gaps_silent else "annotation_only"
    )
    if refine_vad_with_silero:
        summary["activity_label_mode"] += "_with_silero"
    for split in split_names:
        acc = stats_acc[split]
        stats = {
            "conversations": sum(value == split for value in splits.values()),
            "recordings": acc["recordings"], "cuts": acc["cuts"],
            "recording_hours": acc["seconds"] / 3600,
            "asr_valid_cuts": acc["asr_valid_cuts"],
            "turn_labeled_cuts": acc["turn_labeled_cuts"],
            "floor_labeled_cuts": acc["floor_labeled_cuts"],
            "floor_conflict_cuts": acc["floor_conflict_cuts"],
            "conversation_ids": sorted(g for g, value in splits.items() if value == split),
        }
        stats["vad_recordings"] = acc["vad_recordings"]
        stats["vap_steps"] = acc["vap_steps"]
        stats["valid_vap_steps"] = acc["valid_vap_steps"]
        summary["splits"][split] = stats
        logging.info("%s: %d recordings, %d cuts", split, stats["recordings"], stats["cuts"])
        if not stats["cuts"]:
            logging.warning("%s is empty; adjust ratios or provide more conversations", split)
    for name, value in (("speech_event_labels.json", labels),
                        ("turn_labels.json", turn_label_ids), ("prepare_summary.json", summary)):
        with (output_dir / name).open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return summary


def get_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="SmoothConv root with paired WAV/JSON files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cut-mode", choices=("multichannel", "target"), default="multichannel")
    parser.add_argument("--sampling-rate", type=int, default=16000,
                        help="Lazy resampling rate; 0 preserves the original rate")
    parser.add_argument("--text-mode", choices=("plain", "raw"), default="raw",
                        help="plain removes <...> tags; raw_text is always preserved")
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dataset-format", choices=("smoothconv", "duplexconv"),
                        default="smoothconv", help="Input dataset annotation format")
    annotate_vad_vap.add_vad_arguments(parser)
    args = parser.parse_args()
    if args.sampling_rate < 0:
        parser.error("--sampling-rate must be nonnegative")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare_dataset(**vars(get_args()))
