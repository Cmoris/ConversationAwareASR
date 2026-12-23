#!/usr/bin/env python3
"""Print what DualAsrFbankDataModule yields for SmoothConv windows.

Run from the project root:
  python -m data.test_dual_channel_datamodule \
    --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank --split dev
"""

import argparse
import logging

import torch

from data.dual_channel_datamodule import DualAsrFbankDataModule, str2bool

# Frame timing used by Fbank + causal Zipformer (see activity_frame_timing in
# dual_channel_asr_train.py): first decision at 0.1775 s, then every 40 ms.
FRAME_TIMING = (0.1775, 0.040)


def describe(name, value):
    if torch.is_tensor(value):
        print(f"  {name}: shape={tuple(value.shape)} dtype={value.dtype}")
    elif isinstance(value, dict):
        print(f"  {name}: dict keys={list(value.keys())}")
    else:
        print(f"  {name}: {type(value).__name__}")


def show_batch(batch, max_samples):
    print(f"keys: {list(batch.keys())}")
    for key, value in batch.items():
        describe(key, value)

    x = batch["inputs"]
    assert x.ndim == 4 and x.shape[1] == 2, f"Expected (B,2,T,F), got {tuple(x.shape)}"

    cuts = batch.get("cuts")
    for i in range(min(x.size(0), max_samples)):
        print(f"\n  [{i}] {batch['ids'][i]}")
        if cuts:
            print(f"      recording={cuts[i].recording_id} start={cuts[i].start:.2f} "
                  f"dur={cuts[i].duration:.2f}")
        print(f"      frames={batch['input_lens'][i].item()}")
        for c in (0, 1):
            print(f"      ch{c} asr_valid={bool(batch['asr_valid'][i, c])} "
                  f"text={batch['lane_text'][2 * i + c]!r}")
        if "vad_labels" in batch:
            vad = batch["vad_labels"][i]
            vap = batch["vap_labels"][i]
            # Only trailing padding is removed; -100 inside a cut means "ignore".
            used = ((vad != -100).any(0) | (vap != -100)).nonzero()
            length = used[-1].item() + 1 if len(used) else 0
            print(f"      label frames={length}")
            for name, row in (("vad ch0", vad[0].long()), ("vad ch1", vad[1].long()), ("vap", vap)):
                row = row[:length]
                values, counts = row.unique(return_counts=True)
                summary = dict(zip(values.tolist(), counts.tolist()))
                if length > 60:
                    print(f"      {name}: counts={summary} head={row[:30].tolist()} "
                          f"tail={row[-30:].tolist()}")
                else:
                    print(f"      {name}={row.tolist()}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    DualAsrFbankDataModule.add_arguments(parser)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--num-batches", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--with-activity", type=str2bool, default=True,
                        help="Align VAD/VAP labels as in training")
    args = parser.parse_args()
    if args.smoothconv_fbank_dir is None:
        parser.error("--smoothconv-fbank-dir is required")

    args.shuffle = False
    args.drop_last = False
    args.enable_spec_aug = False

    dm = DualAsrFbankDataModule(args, FRAME_TIMING if args.with_activity else None)
    if args.split == "train":
        dl = dm.train_dataloaders(dm.train_cuts())
    elif args.split == "dev":
        dl = dm.valid_dataloaders(dm.valid_cuts())
    else:
        dl = dm.test_dataloaders(dm.test_cuts())

    for i, batch in enumerate(dl):
        if i >= args.num_batches:
            break
        print(f"\n===== batch {i} =====")
        show_batch(batch, args.max_samples)


if __name__ == "__main__":
    main()
