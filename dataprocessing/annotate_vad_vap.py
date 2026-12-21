"""Generate SmoothConv dual-channel VAD and VAP labels from one WAV/JSON pair."""

import argparse
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
import json
import logging
from pathlib import Path
import re

import numpy as np


IGNORE = -100
VAP_EDGES = (0, 20, 60, 120, 200)  # 10 ms frames relative to decision time
VAP_WEIGHTS = np.array([128, 64, 32, 16, 8, 4, 2, 1])


def read_instances(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream, parse_float=Decimal)
    if not isinstance(data.get("instances"), list):
        raise ValueError(f"{path}: expected an instances list")
    return data["instances"]


def frame_span(segment, num_frames):
    try:
        start, end = (Decimal(str(segment[key])) * 100 for key in ("start", "end"))
        if not start.is_finite() or not end.is_finite() or start >= end:
            return None
    except (KeyError, InvalidOperation, ValueError):
        return None
    lo = max(0, int(start.to_integral_value(rounding=ROUND_FLOOR)))
    hi = min(num_frames, int(end.to_integral_value(rounding=ROUND_CEILING)))
    return (lo, hi) if lo < hi else None


def build_vad(instances, num_samples, sample_rate, assume_annotated_gaps_silent=False,
              detected=None):
    """Build [T, 2] labels. Optional detected contains full-track Silero masks."""
    full_frames, remainder = divmod(num_samples * 100, sample_rate)
    frames = full_frames + bool(remainder)
    vad = np.full((frames, 2), 0 if assume_annotated_gaps_silent else IGNORE, dtype=np.int8)
    if detected is not None:
        if detected.shape != vad.shape:
            raise ValueError("VAD detection must use the same 10 ms grid as the recording")
        vad[:] = np.where(detected, IGNORE, 0)
    uncertain = np.zeros_like(vad, dtype=bool)
    redacted = np.zeros_like(vad, dtype=bool)
    speech = np.zeros_like(vad, dtype=bool)
    for index, segment in enumerate(instances):
        channel = segment.get("channelIndex")
        is_redacted = segment.get("sensitiveRedacted") is True
        span = frame_span(segment, frames)
        valid_channel = type(channel) is int and channel in (0, 1)
        if span is None or not valid_channel:
            logging.warning("Invalid VAD interval at instance %d", index)
            if is_redacted:
                lo, hi = span or (0, frames)
                redacted[lo:hi, channel if valid_channel else slice(None)] = True
            continue
        lo, hi = span
        if is_redacted:
            redacted[lo:hi, channel] = True
            continue

        text = segment.get("text", "")
        attributes = segment.get("attributes", {})
        turn = attributes.get("turn")
        if not (re.sub(r"<[^>]*>", "", text).strip() or "<unclear>" in text
                or turn == "backchannel"):
            # An event-only or empty segment needs audio confirmation.
            uncertain[lo:hi, channel] = True
            continue

        active = np.ones(hi - lo, dtype=bool)
        if detected is not None and turn != "backchannel":
            # Keep manual edges and short gaps. Only clear a sustained gap
            # bracketed by detections within this same annotated span.
            positive = np.flatnonzero(detected[lo:hi, channel])
            for gap in np.flatnonzero(np.diff(positive) > 20):
                active[positive[gap] + 1:positive[gap + 1]] = False
        speech[lo:hi, channel] |= active
        if detected is not None:
            vad[lo:hi, channel] = 0

    vad[uncertain] = IGNORE
    vad[speech] = 1
    vad[redacted] = IGNORE
    vad[full_frames:] = IGNORE
    return vad


class ActivityLabels:
    """Query a recording's VAD at the 40 ms decision steps of any cut."""

    def __init__(self, vad, num_samples, sample_rate):
        self.vad = vad
        self.num_samples = num_samples
        self.sample_rate = sample_rate
        self.prefix = np.zeros((len(vad) + 1, 2, 2), dtype=np.int64)
        np.cumsum(np.stack((vad == 1, vad == IGNORE), axis=-1), axis=0, out=self.prefix[1:])

    def _activity_at(self, time):
        # Units are 1/(100 * sample_rate) seconds, so both sample offsets
        # and 10 ms frame edges are exact integers.
        frame, remainder = np.divmod(np.minimum(time, len(self.vad) * self.sample_rate),
                                     self.sample_rate)
        next_frame = np.minimum(frame + 1, len(self.vad))
        return (self.prefix[frame] * self.sample_rate
                + (self.prefix[next_frame] - self.prefix[frame]) * remainder[..., None, None])

    def for_cut(self, start_sample, num_samples):
        """Return cut-local [N, 2] VAD and [N] VAP in physical channel order."""
        rate = self.sample_rate
        steps = num_samples * 100 // (4 * rate)
        decisions = start_sample * 100 + np.arange(1, steps + 1, dtype=np.int64) * (4 * rate)
        current = self._activity_at(decisions) - self._activity_at(decisions - 4 * rate)
        vad = np.where(current[..., 1] > 0, IGNORE, current[..., 0] > 2 * rate)

        edges = np.asarray(VAP_EDGES)
        future = np.diff(self._activity_at(decisions[:, None] + edges * rate), axis=1)
        active = 2 * future[..., 0] > (np.diff(edges) * rate)[None, :, None]
        bits = active.transpose(0, 2, 1).reshape(steps, 8)
        known = ((future[..., 1] == 0).all(axis=(1, 2))
                 & (decisions + VAP_EDGES[-1] * rate <= self.num_samples * 100))
        vap = np.where(known, bits @ VAP_WEIGHTS, IGNORE)
        return {"vad_25hz": vad.tolist(), "vap_25hz": vap.tolist()}


class SileroDetector:
    """Optional full-track speech detection, with one model reused per run."""

    def __init__(self):
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad
        except ImportError as error:
            raise RuntimeError("Silero refinement requires the silero-vad package") from error
        self.get_speech_timestamps = get_speech_timestamps
        self.model = load_silero_vad()

    def __call__(self, recording):
        rate = 16000
        audio = recording.resample(rate).load_audio(channels=[0, 1])
        frames = (recording.num_samples * 100 + recording.sampling_rate - 1) // recording.sampling_rate
        detected = np.zeros((frames, 2), dtype=bool)
        for channel, waveform in enumerate(audio):
            for segment in self.get_speech_timestamps(waveform, self.model, sampling_rate=rate):
                lo = segment["start"] * 100 // rate
                hi = (segment["end"] * 100 + rate - 1) // rate
                detected[lo:hi, channel] = True
        return detected


def annotate_recording(recording, annotation_path, assume_annotated_gaps_silent=False,
                       detector=None):
    if sorted(recording.channel_ids) != [0, 1]:
        raise ValueError(f"{recording.id}: expected physical channels 0 and 1")
    vad = build_vad(read_instances(annotation_path), recording.num_samples,
                    recording.sampling_rate, assume_annotated_gaps_silent,
                    detector(recording) if detector is not None else None)
    return ActivityLabels(vad, recording.num_samples, recording.sampling_rate)


def add_vad_arguments(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assume-annotated-gaps-silent", action="store_true",
                      help="Mark uncovered intervals silent for exhaustively annotated recordings")
    mode.add_argument("--refine-vad-with-silero", action="store_true",
                      help="Run full-track Silero VAD to refine pauses and uncovered intervals")


def main():
    from lhotse import Recording

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--wav", type=Path, help="Defaults to the WAV beside the annotation")
    parser.add_argument("--output", type=Path, required=True)
    add_vad_arguments(parser)
    args = parser.parse_args()
    recording = Recording.from_file(args.wav or args.annotation.with_suffix(".wav"))
    detector = SileroDetector() if args.refine_vad_with_silero else None
    labels = annotate_recording(recording, args.annotation,
                                args.assume_annotated_gaps_silent, detector)
    output = {"recording_id": recording.id, "vad_100hz": labels.vad.tolist(),
              **labels.for_cut(0, recording.num_samples)}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
