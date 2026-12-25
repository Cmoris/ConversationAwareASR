import argparse
from collections import defaultdict
import gzip
import inspect
import json
import logging
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from lhotse import CutSet
from lhotse.dataset import (
    DynamicBucketingSampler,
    SimpleCutSampler,
    SpecAugment,
)
from lhotse.dataset.collation import collate_features
from lhotse.utils import fastcopy
from torch.utils.data import DataLoader

from dataprocessing_main.annotate_vad_vap import ActivityLabels, IGNORE
from dataprocessing_main.preparedata import lane_piece, TURN_CLASSES


def load_smoothconv_segments(feature_dir: Path, split: str, vad_path: Path,
                             frame_timing=None) -> Tuple[CutSet, CutSet]:
    """Pair both physical channels at the exact bounds of each target supervision.

    The sampler uses channel 0, so its metadata describes the target even when
    the annotated speaker is on channel 1. Only the target contributes ASR.
    """
    lanes = ({}, {})
    speakers = defaultdict(lambda: (set(), set()))
    split_dir = feature_dir / split
    local_storage = {name: split_dir / name for name in ("feats", "feats.lca")
                     if (split_dir / name).exists()}
    for channel in (0, 1):
        path = split_dir / f"channel_{channel}.jsonl.gz"
        for cut in CutSet.from_jsonl_lazy(path):
            if cut.recording.num_channels != 2:
                continue
            if cut.channel != channel or cut.id in lanes[channel]:
                raise ValueError(f"Invalid or duplicate channel {channel} segment: {cut.id}")
            if (len(cut.supervisions) > 1
                    or any(s.id != cut.id or s.start != 0 or abs(s.duration - cut.duration) > 1e-6
                           for s in cut.supervisions)):
                raise ValueError(f"{path} requires per-segment features; rerun compute_fbank")
            cut.custom = None  # Read targets from the single annotated channel below.
            # compute_fbank stores absolute paths. A copied split keeps its
            # feature store next to the manifests, on either OS.
            if cut.features is not None:
                name = PureWindowsPath(cut.features.storage_path).name
                if name in local_storage:
                    cut.features = fastcopy(cut.features, storage_path=str(local_storage[name]))
            for supervision in cut.supervisions:
                # Training does not use these vectors; they exhaust host memory.
                supervision.custom.pop("speech_event_labels", None)
                speaker = supervision.custom["attributes"].get("speaker")
                if speaker and speaker.strip().lower() != "unknown":
                    speakers[cut.recording_id][channel].add(speaker.strip())
            lanes[channel][cut.id] = cut
    recordings = {
        rec_id for rec_id, (left, right) in speakers.items()
        if len(left) == len(right) == 1 and left != right
    }

    vads = {}
    if frame_timing is not None:
        with gzip.open(vad_path, "rt", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["recording_id"] in recordings:
                    vads[item["recording_id"]] = item

    if lanes[0].keys() != lanes[1].keys():
        raise ValueError(f"Unpaired segment IDs in {split_dir}")
    by_recording = defaultdict(list)
    for left in lanes[0].values():
        if left.recording_id in recordings:
            by_recording[left.recording_id].append(left)

    segments = ([], [])
    for rec_id in sorted(recordings):
        activity = None
        if frame_timing is not None:
            item = vads.get(rec_id)
            if item is None:
                raise ValueError(f"No VAD for {rec_id} in {vad_path}")
            rate, num_samples = item["sample_rate"], item["num_samples"]
            vad = np.asarray(item["vad_100hz"], dtype=np.int8).reshape(-1, 2)
            activity = ActivityLabels(vad, num_samples, rate)
            first, step = (round(value * rate) for value in frame_timing)

        for left in sorted(by_recording[rec_id], key=lambda cut: (cut.start, cut.id)):
            right = lanes[1][left.id]
            if (left.recording_id != right.recording_id or left.start != right.start
                    or left.duration != right.duration or left.num_frames != right.num_frames):
                raise ValueError(f"Unaligned channel Fbanks for {left.id}")
            target, = left.supervisions + right.supervisions
            channel = target.channel
            meta = target.custom
            text = lane_piece(target.text or "", meta.get("turn"), meta.get("asr_valid", False))
            texts = ["", ""]
            valids = [False, False]
            texts[channel] = text or ""
            valids[channel] = text is not None
            custom = {
                "target_channel": channel,
                "turn_label_id": meta["turn_label_id"],
                "lane_text": texts,
                "asr_valid": valids,
            }
            if activity is not None:
                # Supervisions are segment-relative; VAD uses recording time.
                start = round(left.start * rate)
                end = round(left.end * rate)
                custom.update(activity.for_cut(start, end - start, first, step))
                # The target ends at the cut boundary. Use its last available
                # decision for the floor event and mask the context channel.
                floors = [[IGNORE, IGNORE] for _ in custom["vap_25hz"]]
                holder = meta.get("floor_holder")
                if (floors and meta.get("turn") in TURN_CLASSES
                        and not meta.get("floor_conflict") and holder in (0, 1)):
                    floors[-1][channel] = int(holder != channel)
                custom["floor_labels"] = floors

            segments[0].append(fastcopy(left, custom=custom))
            segments[1].append(right)
    if not segments[0]:
        raise ValueError(f"No eligible two-speaker segments in {feature_dir / split}")
    logging.info("SmoothConv %s: %d two-speaker recordings, %d target segments",
                 split, len(recordings), len(segments[0]))
    return CutSet.from_cuts(segments[0]), CutSet.from_cuts(segments[1])


def str2bool(value):
    # Keep data loading independent of the ASR decoder dependencies.
    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if value.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


class SmoothConvSegmentDataset:
    """Batches of aligned two-channel segments in physical channel order [0, 1].

    lane_text has 2B entries ordered (b0 ch0, b0 ch1, b1 ch0, ...); asr_valid is (B, 2).
    """

    def __init__(self, partners, transforms, return_cuts, use_raw_wav=False, sample_rate=16000,
                 use_cr_ctc=False):
        self.use_raw_wav = use_raw_wav
        self.sample_rate = sample_rate
        self.partners = {cut.id: cut for cut in partners}
        self.transforms = transforms
        self.use_cr_ctc = use_cr_ctc and not use_raw_wav
        self.return_cuts = return_cuts

    def _augment(self, ch0, ch1):
        # Apply each transform to the aligned lane pair, once per view.
        features = torch.cat((ch0, ch1), dim=-1)
        for transform in self.transforms:
            features = transform(features)
        return torch.stack(features.chunk(2, dim=-1), dim=1)

    def __getitem__(self, cuts):
        cuts = list(cuts)
        second = None
        if self.use_raw_wav:
            # Decode each stereo segment once in physical channel order.
            pairs = []
            for cut in cuts:
                recording = cut.recording
                if recording.sampling_rate != self.sample_rate:
                    raise ValueError(f"{cut.id} requires audio at {self.sample_rate} Hz")
                audio = recording.load_audio(offset=cut.start, duration=cut.duration)
                channels = [recording.channel_ids.index(ch) for ch in (0, 1)]
                pairs.append(torch.from_numpy(audio[channels].T))
            lengths = torch.tensor([pair.size(0) for pair in pairs], dtype=torch.long)
            batch = torch.nn.utils.rnn.pad_sequence(pairs, batch_first=True)
            inputs = batch.transpose(1, 2)
        else:
            ch0, lengths = collate_features(CutSet.from_cuts(cuts))
            ch1, lengths_ch1 = collate_features(
                CutSet.from_cuts(self.partners[cut.id] for cut in cuts))
            if not torch.equal(lengths, lengths_ch1):
                raise ValueError("Physical channel feature lengths differ")
            inputs = self._augment(ch0, ch1)
            if self.use_cr_ctc:
                second = self._augment(ch0, ch1)

        metadata = [cut.custom for cut in cuts]
        batch = {
            "inputs": inputs,
            "input_lens": lengths,
            "ids": [cut.id for cut in cuts],
            "duration_ms": [round(cut.duration * 1000) for cut in cuts],
            "lane_text": [text for meta in metadata for text in meta["lane_text"]],
            "asr_valid": torch.tensor([meta["asr_valid"] for meta in metadata], dtype=torch.bool),
        }
        if second is not None:
            batch["cr_inputs"] = second
        if self.return_cuts:
            batch["cuts"] = cuts
        if any("vad_25hz" in meta or "vap_25hz" in meta for meta in metadata):
            vad = [torch.as_tensor(meta.get("vad_25hz", []), dtype=torch.float32).reshape(-1, 2)
                   for meta in metadata]
            vap = [torch.as_tensor(meta.get("vap_25hz", []), dtype=torch.long)
                   for meta in metadata]
            batch["vad_labels"] = torch.nn.utils.rnn.pad_sequence(
                vad, batch_first=True, padding_value=IGNORE).transpose(1, 2)
            batch["vap_labels"] = torch.nn.utils.rnn.pad_sequence(
                vap, batch_first=True, padding_value=IGNORE)
        if any("floor_labels" in meta for meta in metadata):
            floors = [torch.as_tensor(meta.get("floor_labels", []), dtype=torch.long).reshape(-1, 2)
                      for meta in metadata]
            batch["floor_labels"] = torch.nn.utils.rnn.pad_sequence(
                floors, batch_first=True, padding_value=IGNORE).transpose(1, 2)
        return batch


class DualAsrFbankDataModule:
    """One annotated segment per synchronized channel pair."""

    def __init__(self, args: argparse.Namespace, activity_frame_timing=None):
        self.args = args
        self.activity_frame_timing = activity_frame_timing
        self.smoothconv_fbank_dir = getattr(args, "smoothconv_fbank_dir", None)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser):
        group = parser.add_argument_group(
            title="ASR data related options",
            description="Options for preparing PyTorch DataLoaders from Lhotse CutSets.",
        )
        group.add_argument(
            "--smoothconv-fbank-dir", type=Path,
            help="Directory with split/channel_N.jsonl.gz from compute_fbank.py",
        )
        group.add_argument("--activity-manifest-dir", type=Path,
                           help="Directory containing vad_<split>.jsonl.gz (default: Fbank parent)")
        group.add_argument("--max-duration", type=float, default=200.0)
        group.add_argument("--bucketing-sampler", type=str2bool, default=True)
        group.add_argument("--num-buckets", type=int, default=30)
        group.add_argument("--shuffle", type=str2bool, default=True)
        group.add_argument("--drop-last", type=str2bool, default=True)
        group.add_argument("--return-cuts", type=str2bool, default=False)
        group.add_argument("--num-workers", type=int, default=2)
        group.add_argument("--enable-spec-aug", type=str2bool, default=True)
        group.add_argument("--spec-aug-time-warp-factor", type=int, default=80)

    def _input_transforms(self, train: bool, frame_labels: bool = False):
        input_transforms = []
        if train and self.args.enable_spec_aug:
            logging.info("Enable SpecAugment")
            time_warp_factor = 0 if frame_labels else self.args.spec_aug_time_warp_factor
            logging.info("Time warp factor: %s", time_warp_factor)
            num_frame_masks = 10
            num_frame_masks_parameter = inspect.signature(
                SpecAugment.__init__
            ).parameters["num_frame_masks"]
            if num_frame_masks_parameter.default == 1:
                num_frame_masks = 2
            input_transforms.append(
                SpecAugment(
                    time_warp_factor=time_warp_factor,
                    num_frame_masks=num_frame_masks,
                    features_mask_size=27,
                    num_feature_masks=2,
                    frames_mask_size=100,
                )
            )
        return input_transforms

    def _make_dataset(self, cuts_ch1: CutSet, train: bool, frame_labels: bool = False):
        raw = getattr(self.args, "use_raw_wav", False)
        cr = train and getattr(self.args, "use_cr_ctc", False)
        return SmoothConvSegmentDataset(
            cuts_ch1, [] if raw else self._input_transforms(train, frame_labels or cr),
            self.args.return_cuts,
            use_cr_ctc=cr and not raw and self.args.enable_spec_aug,
            use_raw_wav=raw, sample_rate=getattr(self.args, "sample_rate", 16000),
        )

    def train_dataloaders(
        self,
        cuts_train: Tuple[CutSet, CutSet],
        sampler_state_dict: Optional[Dict[str, Any]] = None,
    ) -> DataLoader:

        cuts_ch0, cuts_ch1 = cuts_train
        frame_labels = self.activity_frame_timing is not None
        train = self._make_dataset(cuts_ch1, train=True, frame_labels=frame_labels)

        if self.args.bucketing_sampler:
            logging.info("Using DynamicBucketingSampler on paired cut IDs.")
            train_sampler = DynamicBucketingSampler(
                cuts_ch0,
                max_duration=self.args.max_duration,
                shuffle=self.args.shuffle,
                num_buckets=min(len(cuts_ch0), self.args.num_buckets),
                drop_last=self.args.drop_last,
            )
        else:
            logging.info("Using SimpleCutSampler on paired cut IDs.")
            train_sampler = SimpleCutSampler(
                cuts_ch0,
                max_duration=self.args.max_duration,
                shuffle=self.args.shuffle,
            )

        if sampler_state_dict is not None:
            logging.info("Loading sampler state dict")
            train_sampler.load_state_dict(sampler_state_dict)

        return DataLoader(
            train,
            sampler=train_sampler,
            batch_size=None,
            num_workers=self.args.num_workers,
            persistent_workers=False,
        )

    def valid_dataloaders(self, cuts_valid: Tuple[CutSet, CutSet]) -> DataLoader:
        return self._eval_dataloader(cuts_valid)

    def test_dataloaders(self, cuts: Tuple[CutSet, CutSet]) -> DataLoader:
        return self._eval_dataloader(cuts)

    def _eval_dataloader(self, cuts):
        ch0, ch1 = cuts
        return DataLoader(
            self._make_dataset(ch1, train=False),
            batch_size=None,
            sampler=SimpleCutSampler(ch0, max_duration=self.args.max_duration, shuffle=False),
            num_workers=self.args.num_workers,
        )

    def inference_dataloader(self, split: str, limit: Optional[int] = None) -> DataLoader:
        cuts, partners = self._load_pair(split)
        if limit:
            cuts = cuts.subset(first=min(limit, len(cuts)))
        return self._eval_dataloader((cuts, partners))

    def _load_pair(self, split: str) -> Tuple[CutSet, CutSet]:
        directory = (getattr(self.args, "activity_manifest_dir", None)
                     or self.smoothconv_fbank_dir.parent)
        return load_smoothconv_segments(
            self.smoothconv_fbank_dir, split, directory / f"vad_{split}.jsonl.gz",
            self.activity_frame_timing)

    @lru_cache()
    def train_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("train")

    @lru_cache()
    def valid_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("dev")

    @lru_cache()
    def test_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("test")
