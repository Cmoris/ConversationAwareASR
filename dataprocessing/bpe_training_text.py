"""Export the ASR text for BPE from the two-speaker SmoothConv train split."""

import argparse
from pathlib import Path

from data.dual_channel_datamodule import load_smoothconv_dyads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fbank-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    targets, _ = load_smoothconv_dyads(args.fbank_dir, "train")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("x", encoding="utf-8") as output:
        for cut in targets:
            if cut.custom["asr_valid"]:
                text = " ".join(cut.supervisions[0].text.split())
                if text:
                    output.write(text + "\n")
                    count += 1
    print(f"Wrote {count} training utterances to {args.output}")


if __name__ == "__main__":
    main()
