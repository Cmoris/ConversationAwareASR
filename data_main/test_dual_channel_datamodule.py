#!/usr/bin/env python3
"""Inspect actual paired training batches from SmoothConv or DuplexConv.

Run from the project root:
  python -m data_main.test_dual_channel_datamodule \
    --smoothconv-fbank-dir dataprocessing_main/duplexconv_cuts/fbank --split dev
"""

import argparse
import logging
from itertools import islice

import torch

from data_main.dual_channel_datamodule import DualAsrFbankDataModule, str2bool
from dataprocessing_main.annotate_vad_vap import IGNORE
from dataprocessing_main.preparedata import TURN_CLASSES


def describe(name, value):
    if torch.is_tensor(value):
        print(f"  {name}: shape={tuple(value.shape)} dtype={value.dtype}")
    elif isinstance(value, dict):
        print(f"  {name}: dict keys={list(value.keys())}")
    elif isinstance(value, list):
        print(f"  {name}: list len={len(value)}")
    else:
        print(f"  {name}: {type(value).__name__}")


def show_labels(name, row, preview, floor=False):
    row = row.long()
    valid = row[row != IGNORE]
    values, counts = valid.unique(return_counts=True)
    most_common = sorted(zip(values.tolist(), counts.tolist()), key=lambda pair: -pair[1])
    print(f"      {name}: valid={valid.numel()} ignored={row.numel() - valid.numel()} "
          f"distinct={values.numel()} top_counts={dict(most_common[:8])}")
    if preview:
        print(f"        first frames={row[:preview].tolist()}")
    if floor:
        indices = (row != IGNORE).nonzero(as_tuple=True)[0][:preview]
        print(f"        event frames (0=self, 1=other)={dict(zip(indices.tolist(), row[indices].tolist()))}")


def show_batch(batch, max_samples, frame_timing, sample_rate, preview):
    print(f"keys: {list(batch.keys())}")
    for key, value in batch.items():
        describe(key, value)

    x = batch["inputs"]
    assert x.ndim in (3, 4) and x.shape[1] == 2, f"Expected paired input, got {tuple(x.shape)}"
    for i in range(x.size(0)):
        assert batch["asr_valid"][i].sum() <= 1
        texts = batch["lane_text"][2 * i:2 * i + 2]
        assert sum(bool(text) for text in texts) <= 1
        assert sum(text.count(f"<{turn}>") for text in texts for turn in TURN_CLASSES) <= 1
    print("inputs layout:", "[B, 2, samples]" if x.ndim == 3 else "[B, 2, Fbank frames, bins]")
    print("lane_text order: b0/ch0, b0/ch1, b1/ch0, b1/ch1, ...")
    if frame_timing is not None:
        first, step = (round(value * sample_rate) for value in frame_timing)
        print(f"label grid: first={first * 1000 / sample_rate:g} ms, "
              f"stride={step * 1000 / sample_rate:g} ms, ignore={IGNORE}")

    cuts = batch.get("cuts")
    for i in range(min(x.size(0), max_samples)):
        print(f"\n  [{i}] {batch['ids'][i]}")
        if cuts:
            meta = cuts[i].custom
            channel = meta["target_channel"]
            turn_id = meta["turn_label_id"]
            assert not batch["asr_valid"][i, 1 - channel]
            assert not batch["lane_text"][2 * i + 1 - channel]
            print(f"      target_channel={channel} turn_label_id={turn_id}")
            print(f"      recording={cuts[i].recording_id} start={cuts[i].start:.2f} "
                  f"dur={cuts[i].duration:.2f}")
        length = batch["input_lens"][i].item()
        duration_ms = batch["duration_ms"][i]
        unit = "samples" if x.ndim == 3 else "fbank_frames"
        print(f"      {unit}={length} duration_ms={duration_ms}")
        for c in (0, 1):
            print(f"      ch{c} asr_valid={bool(batch['asr_valid'][i, c])} "
                  f"text={batch['lane_text'][2 * i + c]!r}")
            if preview and length:
                values = x[i, c, :preview] if x.ndim == 3 else x[i, c, 0, :preview]
                print(f"        {'samples' if x.ndim == 3 else 'first Fbank frame bins'}"
                      f"={[round(v, 4) for v in values.tolist()]}")
        if frame_timing is not None:
            # Cut duration identifies real label frames, even when all labels
            # toward the end of a cut are ignored.
            samples = round(duration_ms * sample_rate / 1000)
            frames = max(0, 1 + (samples - first) // step)
            print(f"      label frames={frames}")
            for name in ("floor_labels", "vad_labels", "vap_labels"):
                if name not in batch:
                    continue
                labels = batch[name][i, ..., :frames]
                if labels.ndim == 1:
                    show_labels(name, labels, preview)
                else:
                    for c, row in enumerate(labels):
                        show_labels(f"{name} ch{c}", row, preview,
                                    floor=name == "floor_labels")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    DualAsrFbankDataModule.add_arguments(parser)
    parser.set_defaults(num_workers=0)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--num-batches", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--preview", type=int, default=8, help="Number of values to preview")
    parser.add_argument("--with-activity", type=str2bool, default=True,
                        help="Show Floor, VAD and VAP labels aligned as in training")
    parser.add_argument("--encoder-type", choices=["zapformer", "zipformer"], default="zapformer")
    parser.add_argument("--causal", type=str2bool, default=True)
    parser.add_argument("--strict-streaming", type=str2bool, default=True)
    parser.add_argument("--use-raw-wav", type=str2bool, default=False)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()
    if args.smoothconv_fbank_dir is None:
        parser.error("--smoothconv-fbank-dir is required")
    if args.num_batches < 1 or args.max_samples < 1 or args.preview < 0:
        parser.error("--num-batches and --max-samples must be positive; --preview can be zero")
    if args.sample_rate <= 0:
        parser.error("Sample rate must be positive")

    args.shuffle = False
    args.drop_last = False
    args.enable_spec_aug = False

    frame_timing = None
    if args.with_activity:
        from dual_channel_asr_train import activity_frame_timing, get_params

        params = get_params()
        params.update(vars(args))
        frame_timing = activity_frame_timing(params)
    dm = DualAsrFbankDataModule(args, frame_timing)
    if args.split == "train":
        dl = dm.train_dataloaders(dm.train_cuts())
    elif args.split == "dev":
        dl = dm.valid_dataloaders(dm.valid_cuts())
    else:
        dl = dm.test_dataloaders(dm.test_cuts())

    for i, batch in enumerate(islice(dl, args.num_batches)):
        print(f"\n===== batch {i} =====")
        show_batch(batch, args.max_samples, frame_timing, args.sample_rate, args.preview)


if __name__ == "__main__":
    main()
