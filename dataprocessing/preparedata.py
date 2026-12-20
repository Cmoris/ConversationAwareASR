"""Prepare SmoothConv cuts or continuous SmoothConv/DuplexConv session manifests.

In session mode each stereo recording retains both tracks and frame targets.
In legacy modes each annotation produces one cut with one target supervision. Multichannel cuts
keep all synchronized channels. Empty transcripts are retained for event tasks.
Every utterance has a fixed-length speech_event_labels vector using the global
class order in speech_event_labels.json, shared by train/dev/test.
Turn labels use a separate global mapping in turn_labels.json. Missing turn
annotations have turn_label_id=-100 and an all-zero turn_labels vector.
"""

import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
import logging
import math
from pathlib import Path
import random
import re

from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
from lhotse.cut import MonoCut, MultiCut
from lhotse.qa import validate_recordings_and_supervisions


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
    return {g: "dev" if i < n_dev else "test" if i < n_dev + n_test else "train"
            for i, g in enumerate(groups)}


def prepare_recording(annotation_path, data_dir, cut_mode="multichannel",
                      sampling_rate=16000, text_mode="plain"):
    """Return recording-relative supervisions and cuts with local supervisions."""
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
    return recording, supervisions, cuts


def prepare_dataset(data_dir, output_dir, cut_mode="multichannel", sampling_rate=16000,
                    text_mode="plain", dev_ratio=0.1, test_ratio=0.1, seed=42,
                    overwrite=False, delay_ms=0, duplex_layout=False):
    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if not data_dir.is_dir():
        raise NotADirectoryError(data_dir)
    if duplex_layout:
        if cut_mode != "session":
            raise ValueError("--duplex-layout requires --cut-mode session")
        domains = [p for p in data_dir.iterdir() if p.is_dir() and (p / "audios").is_dir()]
        annotations = sorted(path for domain in domains for path in domain.rglob("*.json"))
    else:
        annotations = sorted(data_dir.rglob("*.json"))
    if cut_mode == "session":
        annotations = [p for p in annotations if not re.search(
            r"(?:^|[^a-z]|smoothconv)bench(?:mark)?(?:[^a-z]|$)",
            (data_dir.name + "/" + p.relative_to(data_dir).as_posix()).lower())]
    elif delay_ms:
        raise ValueError("--delay-ms requires --cut-mode session")
    if not annotations:
        raise ValueError(f"No JSON annotations found in {data_dir}")
    splits = split_conversations(
        (conversation_id(p.stem) for p in annotations), dev_ratio, test_ratio, seed)
    if cut_mode == "session":
        if __package__:
            from .floor_sessions import write_sessions
        else:
            from floor_sessions import write_sessions
        recordings = None
        if duplex_layout:
            if __package__:
                from .duplex_layout import index_recordings
            else:
                from duplex_layout import index_recordings
            recordings = index_recordings(data_dir, annotations)
        return write_sessions(data_dir, output_dir, annotations, splits, conversation_id,
                              sampling_rate, delay_ms, overwrite, recordings)
    filenames = [f"{kind}_{split}.jsonl.gz"
                 for split in ("train", "dev", "test")
                 for kind in ("recordings", "supervisions", "smoothconv_cuts")]
    filenames += ["speech_event_labels.json", "turn_labels.json", "prepare_summary.json"]
    existing = [str(output_dir / name) for name in filenames if (output_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Outputs already exist; use --overwrite: {existing}")
    buckets = {s: {"recordings": [], "supervisions": [], "cuts": []}
               for s in ("train", "dev", "test")}
    event_counts, channel_counts, turn_counts = Counter(), Counter(), Counter()
    for index, path in enumerate(annotations, 1):
        recording, supervisions, cuts = prepare_recording(
            path, data_dir, cut_mode, sampling_rate, text_mode)
        bucket = buckets[splits[conversation_id(path.stem)]]
        bucket["recordings"].append(recording)
        bucket["supervisions"].extend(supervisions)
        bucket["cuts"].extend(cuts)
        channel_counts[recording.num_channels] += 1
        for supervision in supervisions:
            event_counts.update(supervision.custom["speech_events"])
            if supervision.custom["turn_label_present"]:
                turn_counts[supervision.custom["turn"]] += 1
        if index % 100 == 0:
            logging.info("Read %d/%d recordings", index, len(annotations))
    # Fix a single class order across every split before serializing utterances.
    # An utterance may have multiple positive classes. Missing annotations are
    # distinguished from an explicitly empty list by event_labels_present.
    labels = {label: i for i, label in enumerate(sorted(event_counts))}
    turn_label_ids = {label: i for i, label in enumerate(sorted(turn_counts))}
    for bucket in buckets.values():
        items = bucket["supervisions"] + bucket["cuts"]
        for item in items:
            vector = [0] * len(labels)
            for event in item.custom["speech_events"]:
                vector[labels[event]] = 1
            item.custom["speech_event_labels"] = vector
            turn_id = turn_label_ids.get(item.custom["turn"], -100)
            turn_vector = [0] * len(turn_label_ids)
            if turn_id != -100:
                turn_vector[turn_id] = 1
            item.custom["turn_label_id"] = turn_id
            item.custom["turn_labels"] = turn_vector
        # Cut-relative supervisions also carry the same numeric targets.
        for cut in bucket["cuts"]:
            cut.supervisions[0].custom["speech_event_labels"] = list(
                cut.custom["speech_event_labels"])
            cut.supervisions[0].custom["turn_label_id"] = cut.custom["turn_label_id"]
            cut.supervisions[0].custom["turn_labels"] = list(cut.custom["turn_labels"])
    # Validate every split before writing output; this does not load audio samples.
    for bucket in buckets.values():
        if not bucket["recordings"]:
            continue  # Lhotse's recording-set validator requires a nonempty set.
        validate_recordings_and_supervisions(
            RecordingSet.from_recordings(bucket["recordings"]),
            SupervisionSet.from_segments(bucket["supervisions"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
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
    for split, bucket in buckets.items():
        save_manifest(RecordingSet.from_recordings(bucket["recordings"]),
                      output_dir / f"recordings_{split}.jsonl.gz")
        save_manifest(SupervisionSet.from_segments(bucket["supervisions"]),
                      output_dir / f"supervisions_{split}.jsonl.gz")
        save_manifest(CutSet.from_cuts(bucket["cuts"]),
                      output_dir / f"smoothconv_cuts_{split}.jsonl.gz")
        stats = {
            "conversations": sum(value == split for value in splits.values()),
            "recordings": len(bucket["recordings"]), "cuts": len(bucket["cuts"]),
            "recording_hours": sum(r.duration for r in bucket["recordings"]) / 3600,
            "asr_valid_cuts": sum(c.custom["asr_valid"] for c in bucket["cuts"]),
            "turn_labeled_cuts": sum(c.custom["turn_label_present"] for c in bucket["cuts"]),
            "conversation_ids": sorted(g for g, value in splits.items() if value == split),
        }
        summary["splits"][split] = stats
        logging.info("%s: %d recordings, %d cuts", split, stats["recordings"], stats["cuts"])
        if not bucket["cuts"]:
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
                        help="Root with paired WAV/JSON files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cut-mode", choices=("multichannel", "target", "session"), default="multichannel")
    parser.add_argument("--delay-ms", type=int, default=0,
                        help="Session boundary confirmation delay in milliseconds")
    parser.add_argument("--sampling-rate", type=int, default=16000,
                        help="Lazy resampling rate; 0 preserves the original rate")
    parser.add_argument("--text-mode", choices=("plain", "raw"), default="raw",
                        help="plain removes <...> tags; raw_text is always preserved")
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--duplex-layout", action="store_true",
                        help="Find WAVs in each DuplexConv domain's audios directory and TAR shards")
    args = parser.parse_args()
    if args.sampling_rate < 0:
        parser.error("--sampling-rate must be nonnegative")
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare_dataset(**vars(get_args()))
