"""Count <...> markup tags in the transcripts of fbank cut manifests."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

TAG = re.compile(r"<[^<>\s]+>")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbank-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--top", type=int, default=50, help="Show this many tags; 0 shows all.")
    args = parser.parse_args()

    for fbank_dir in args.fbank_dir:
        tags, utts_with_tag = Counter(), Counter()
        total = tagged = emptied = 0
        for split in args.splits:
            for channel in (0, 1):
                path = fbank_dir / split / f"channel_{channel}.jsonl.gz"
                # Only the target channel carries the supervision, so each utterance is counted once.
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    for line in f:
                        for supervision in json.loads(line)["supervisions"]:
                            text = supervision.get("text") or ""
                            found = TAG.findall(text)
                            total += 1
                            if found:
                                tagged += 1
                                tags.update(found)
                                utts_with_tag.update(set(found))
                                if not TAG.sub("", text).strip():
                                    emptied += 1

        print(f"== {fbank_dir} ({', '.join(args.splits)})")
        print(f"utterances: {total}, with tags: {tagged}, tag-only: {emptied}")
        print(f"distinct tags: {len(tags)}, tag occurrences: {sum(tags.values())}")
        print(f"{'tag':<24}{'count':>10}{'utts':>10}")
        for tag, count in tags.most_common(args.top or None):
            print(f"{tag:<24}{count:>10}{utts_with_tag[tag]:>10}")
        print()


if __name__ == "__main__":
    main()
