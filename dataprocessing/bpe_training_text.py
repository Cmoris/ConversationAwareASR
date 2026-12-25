"""Export tagged lane-transcript pieces for BPE from the two-speaker train splits."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path

if __package__:
    from .preparedata import lane_piece
else:
    from preparedata import lane_piece


def iter_cuts(fbank_dir, channel):
    # Parse raw JSON lines; building Lhotse objects for every cut is too CPU-heavy.
    path = fbank_dir / "train" / f"channel_{channel}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            cut = json.loads(line)
            if len(cut["recording"]["channel_ids"]) == 2:
                yield cut


def dyad_recordings(fbank_dir):
    """Same rule as load_smoothconv_segments: one distinct labelled speaker per channel."""
    speakers = defaultdict(lambda: (set(), set()))
    for channel in (0, 1):
        for cut in iter_cuts(fbank_dir, channel):
            for supervision in cut["supervisions"]:
                speaker = supervision.get("custom", {}).get("attributes", {}).get("speaker")
                if speaker and speaker.strip().lower() != "unknown":
                    speakers[cut["recording"]["id"]][channel].add(speaker.strip())
    return {
        rec_id for rec_id, (left, right) in speakers.items()
        if len(left) == len(right) == 1 and left != right
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbank-dir", type=Path, nargs="+", required=True,
                        help="One or more fbank dirs; their train texts share one BPE.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    count = 0
    with ExitStack() as stack:
        output = None
        for fbank_dir in args.fbank_dir:
            recordings = dyad_recordings(fbank_dir)
            for channel in (0, 1):
                for cut in iter_cuts(fbank_dir, channel):
                    if cut["recording"]["id"] not in recordings:
                        continue
                    for supervision in cut["supervisions"]:
                        custom = supervision.get("custom") or {}
                        piece = lane_piece(supervision.get("text") or "", custom.get("turn"),
                                           custom.get("asr_valid", False))
                        if piece is None:
                            continue
                        if output is None:
                            output = stack.enter_context(args.output.open("x", encoding="utf-8"))
                        output.write(piece + "\n")
                        count += 1
            print(f"{fbank_dir}: {len(recordings)} two-speaker recordings, "
                  f"{count} training segments so far")
    if count == 0:
        parser.error("No eligible two-speaker training transcripts found in the Fbank manifests")
    print(f"Wrote {count} training segments to {args.output}")


if __name__ == "__main__":
    main()
