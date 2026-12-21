import argparse
from collections import defaultdict
import gzip
import inspect
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from lhotse import CutSet, Fbank, FbankConfig, load_manifest_lazy
from lhotse.dataset import (
    DynamicBucketingSampler,
    K2SpeechRecognitionDataset,
    SimpleCutSampler,
    SpecAugment,
)
from lhotse.dataset.input_strategies import AudioSamples, OnTheFlyFeatures, PrecomputedFeatures
from lhotse.dataset.collation import collate_features
from torch.utils.data import DataLoader

from dataprocessing.annotate_vad_vap import ActivityLabels, IGNORE


def align_activity_labels(targets, path, frame_timing):
    """Recompute cut labels at the frontend's decision times using recording VAD."""
    if not path.is_file():
        if any("vad_25hz" in cut.custom for cut in targets):
            logging.warning("Missing %s; using the nominal 25 Hz cut labels", path)
        return
    by_recording = defaultdict(list)
    for cut in targets:
        by_recording[cut.recording_id].append(cut)
    first_seconds, step_seconds = frame_timing
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            cuts = by_recording.pop(item["recording_id"], [])
            if not cuts:
                continue
            recording = cuts[0].recording
            rate = item.get("sample_rate", recording.sampling_rate)
            samples = item.get("num_samples", recording.num_samples)
            vad = np.asarray(item["vad_100hz"], dtype=np.int8)
            labels = ActivityLabels(vad, samples, rate)
            first = round(first_seconds * rate)
            step = round(step_seconds * rate)
            for cut in cuts:
                start = round(cut.start * rate)
                end = round((cut.start + cut.duration) * rate)
                cut.custom.update(labels.for_cut(start, end - start, first, step))


def str2bool(value):
    # Keep data loading independent of the ASR decoder dependencies.
    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if value.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


class SmoothConvDyadicDataset:
    """Keep physical channels [0, 1] fixed. Each row has one annotated utterance."""

    def __init__(self, partners, transforms, return_cuts, use_raw_wav=False, sample_rate=16000):
        self.use_raw_wav = use_raw_wav
        self.sample_rate = sample_rate
        self.partners = {cut.id: cut for cut in partners}
        self.transforms = transforms
        self.return_cuts = return_cuts

    def __getitem__(self, targets):
        # Sampling follows supervision IDs. Input order follows the recording.
        targets = list(targets)
        target_channels = torch.tensor([cut.channel for cut in targets])
        lanes = ([], [])
        for target in targets:
            partner = self.partners[target.id]
            if {target.channel, partner.channel} != {0, 1}:
                raise ValueError(f"Expected physical channels 0 and 1 for {target.id}")
            lanes[target.channel].append(target)
            lanes[partner.channel].append(partner)

        if self.use_raw_wav:
            # Decode each stereo segment once in physical channel order.
            pairs = []
            for target in targets:
                recording = target.recording
                if recording.sampling_rate != self.sample_rate:
                    raise ValueError(f"{target.id} requires audio at {self.sample_rate} Hz")
                audio = recording.load_audio(offset=target.start, duration=target.duration)
                channels = [recording.channel_ids.index(ch) for ch in (0, 1)]
                pairs.append(torch.from_numpy(audio[channels].T))
            lengths = torch.tensor([pair.size(0) for pair in pairs], dtype=torch.long)
            batch = torch.nn.utils.rnn.pad_sequence(pairs, batch_first=True)
            ch0, ch1 = batch.unbind(dim=2)
        else:
            ch0, lengths = collate_features(CutSet.from_cuts(lanes[0]))
            ch1, lengths_ch1 = collate_features(CutSet.from_cuts(lanes[1]))
            if not torch.equal(lengths, lengths_ch1):
                raise ValueError("Physical channel feature lengths differ")
            # Apply time warping once to the two aligned lanes.
            features = torch.cat((ch0, ch1), dim=-1)
            for transform in self.transforms:
                features = transform(features)
            ch0, ch1 = features.chunk(2, dim=-1)
        metadata = [cut.custom for cut in targets]
        supervisions = {
            "text": [cut.supervisions[0].text for cut in targets],
            "sequence_idx": torch.arange(len(targets), dtype=torch.int32),
            ("start_sample" if self.use_raw_wav else "start_frame"): torch.zeros_like(lengths),
            ("num_samples" if self.use_raw_wav else "num_frames"): lengths,
        }
        if self.return_cuts:
            supervisions["cut"] = targets

        def channel_supervisions(channel):
            # Retain original batch indices even when only a subset belongs here.
            rows = (target_channels == channel).nonzero(as_tuple=True)[0]
            return {
                key: value[rows] if torch.is_tensor(value) else [value[i] for i in rows.tolist()]
                for key, value in supervisions.items()
            }

        batch = {
            "inputs": torch.stack((ch0, ch1), dim=1),
            "input_lens": lengths,
            "inputs_ch0": ch0,
            "inputs_ch1": ch1,
            "input_lens_ch0": lengths,
            "input_lens_ch1": lengths,
            "supervisions": supervisions,
            "supervisions_ch0": channel_supervisions(0),
            "supervisions_ch1": channel_supervisions(1),
            "target_channel": target_channels,
            "partner_channel": 1 - target_channels,
            "event_labels_present": torch.tensor([meta["event_labels_present"] for meta in metadata]),
            "turn_label_id": torch.tensor([meta["turn_label_id"] for meta in metadata]),
            "turn_labels": torch.tensor([meta["turn_labels"] for meta in metadata], dtype=torch.float32),
            "turn_label_present": torch.tensor([meta["turn_label_present"] for meta in metadata]),
            # Physical channel (0/1) holding the floor after this event; -100 if unknown.
            "floor_label_id": torch.tensor([meta.get("floor_label_id", -100) for meta in metadata]),
            "asr_valid": torch.tensor([meta["asr_valid"] for meta in metadata]),
        }
        if any("vad_25hz" in meta or "vap_25hz" in meta for meta in metadata):
            vad = [torch.as_tensor(meta.get("vad_25hz", []), dtype=torch.float32).reshape(-1, 2)
                   for meta in metadata]
            vap = [torch.as_tensor(meta.get("vap_25hz", []), dtype=torch.long)
                   for meta in metadata]
            batch["vad_labels"] = torch.nn.utils.rnn.pad_sequence(
                vad, batch_first=True, padding_value=IGNORE).transpose(1, 2)
            batch["vap_labels"] = torch.nn.utils.rnn.pad_sequence(
                vap, batch_first=True, padding_value=IGNORE)
        return batch


def load_smoothconv_dyads(feature_dir: Path, split: str) -> Tuple[CutSet, CutSet]:
    """Select recordings with one distinct labelled speaker per physical channel."""
    lanes = []
    speakers = defaultdict(lambda: (set(), set()))
    for channel in (0, 1):
        lane = {}
        path = feature_dir / split / f"channel_{channel}.jsonl.gz"
        for cut in CutSet.from_jsonl_lazy(path):
            if cut.recording.num_channels != 2:
                continue
            if cut.channel != channel or cut.id in lane:
                raise ValueError(f"Invalid or duplicate channel {channel} cut: {cut.id}")
            # Training does not use these vectors. With thousands of event
            # classes, keeping them for every cut exhausts host memory.
            cut.custom.pop("speech_event_labels", None)
            for supervision in cut.supervisions:
                supervision.custom.pop("speech_event_labels", None)
            lane[cut.id] = cut
            for supervision in cut.supervisions:
                speaker = supervision.custom["attributes"].get("speaker")
                if speaker and speaker.strip().lower() != "unknown":
                    speakers[cut.recording_id][channel].add(speaker.strip())
        lanes.append(lane)

    recordings = {
        rec_id for rec_id, (left, right) in speakers.items()
        if len(left) == len(right) == 1 and left != right
    }
    targets, partners = [], []
    for cut_id in sorted(lanes[0].keys() | lanes[1].keys()):
        left, right = (lane.get(cut_id) for lane in lanes)
        reference = left if left is not None else right
        if reference.recording_id not in recordings:
            continue
        if left is None or right is None:
            raise ValueError(f"Missing partner Fbank for {cut_id}")
        if (left.recording_id, left.start, left.duration, left.num_frames, left.num_features) != (
            right.recording_id, right.start, right.duration, right.num_frames, right.num_features
        ):
            raise ValueError(f"Unaligned channel Fbanks for {cut_id}")
        target, partner = (left, right) if left.custom["target_channel"] == 0 else (right, left)
        if len(target.supervisions) != 1 or partner.supervisions:
            raise ValueError(f"Expected exactly one target supervision for {cut_id}")
        targets.append(target)
        partners.append(partner)
    if not targets:
        raise ValueError(f"No eligible two-speaker recordings in {feature_dir / split}")
    logging.info("SmoothConv %s: %d two-speaker recordings, %d pairs", split, len(recordings), len(targets))
    return CutSet.from_cuts(targets), CutSet.from_cuts(partners)


class DualChannelK2SpeechRecognitionDataset:
    """
    Wrap two single-channel Lhotse CutSets into one dual-channel batch.

    The sampler samples from channel 0 CutSet. For each sampled cut id, this
    dataset fetches the cut with the same id from channel 1 CutSet, runs the
    normal K2SpeechRecognitionDataset pipeline on both sides, and returns:

        batch["inputs"]:        [B, 2, T] for AudioSamples
                              or [B, 2, T, F] for OnTheFlyFeatures
        batch["input_lens"]:    max(input_lens_ch0, input_lens_ch1)
        batch["inputs_ch0"] / batch["inputs_ch1"]
        batch["input_lens_ch0"] / batch["input_lens_ch1"]
        batch["supervisions_ch0"] / batch["supervisions_ch1"]

    `batch["supervisions"]` is kept as channel 0 for compatibility with
    existing icefall/k2 training code.
    """

    def __init__(
        self,
        cuts_ch1: CutSet,
        input_strategy,
        input_transforms=None,
        return_cuts: bool = False,
    ):
        self.cuts_ch1_by_id = {c.id: c for c in cuts_ch1}
        self.dataset_ch0 = K2SpeechRecognitionDataset(
            input_strategy=input_strategy,
            input_transforms=input_transforms or [],
            return_cuts=return_cuts,
        )
        self.dataset_ch1 = K2SpeechRecognitionDataset(
            input_strategy=input_strategy,
            input_transforms=input_transforms or [],
            return_cuts=return_cuts,
        )

    @staticmethod
    def _pad_time(x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Pad tensor on its time dimension. Expected [B,T] or [B,T,F]."""
        cur_len = x.shape[1]
        if cur_len == target_len:
            return x
        pad_len = target_len - cur_len
        if pad_len < 0:
            return x[:, :target_len]
        if x.ndim == 2:      # [B, T]
            return F.pad(x, (0, pad_len))
        if x.ndim == 3:      # [B, T, F]
            return F.pad(x, (0, 0, 0, pad_len))
        raise ValueError(f"Unsupported input shape: {tuple(x.shape)}")

    def __getitem__(self, cuts_ch0: CutSet) -> Dict[str, Any]:
        missing = [c.id for c in cuts_ch0 if c.id not in self.cuts_ch1_by_id]
        if missing:
            raise KeyError(
                f"{len(missing)} cuts from channel 0 are missing in channel 1. "
                f"Examples: {missing[:5]}"
            )

        cuts_ch1 = CutSet.from_cuts(self.cuts_ch1_by_id[c.id] for c in cuts_ch0)

        batch_ch0 = self.dataset_ch0[cuts_ch0]
        batch_ch1 = self.dataset_ch1[cuts_ch1]

        x0 = batch_ch0["inputs"]
        x1 = batch_ch1["inputs"]
        target_len = max(x0.shape[1], x1.shape[1])
        x0 = self._pad_time(x0, target_len)
        x1 = self._pad_time(x1, target_len)

        batch = dict(batch_ch0)
        batch["inputs_ch0"] = x0
        batch["inputs_ch1"] = x1
        batch["input_lens_ch0"] = batch_ch0["supervisions"].get("num_frames", batch_ch0["supervisions"].get("num_samples", None))
        batch["input_lens_ch1"] = batch_ch1["supervisions"].get("num_frames", batch_ch1["supervisions"].get("num_samples", None))
        batch["supervisions_ch0"] = batch_ch0["supervisions"]
        batch["supervisions_ch1"] = batch_ch1["supervisions"]

        # [B, 2, T] for raw samples, [B, 2, T, F] for fbank/features.
        batch["inputs"] = torch.stack([x0, x1], dim=1)
        batch["input_lens"] = torch.maximum(
            batch["input_lens_ch0"], batch["input_lens_ch1"]
        )

        return batch


class DualAsrFbankDataModule:
    """DataModule for dual-channel k2 ASR experiments."""

    def __init__(self, args: argparse.Namespace, activity_frame_timing=None):
        self.args = args
        self.activity_frame_timing = activity_frame_timing
        self.smoothconv_fbank_dir = getattr(args, "smoothconv_fbank_dir", None)
        if self.smoothconv_fbank_dir is not None and args.on_the_fly_feats:
            raise ValueError("SmoothConv dyads require precomputed Fbanks")

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser):
        group = parser.add_argument_group(
            title="ASR data related options",
            description="Options for preparing PyTorch DataLoaders from Lhotse CutSets.",
        )
        group.add_argument(
            "--manifest-dir",
            type=Path,
            default=Path("data/manifests"),
            help="Backward-compatible single manifest dir. Used as ch0 when --manifest-dir-ch0 is not set.",
        )
        group.add_argument(
            "--manifest-dir-ch0",
            type=Path,
            default=None,
            help="Path to channel 0/A manifest directory.",
        )
        group.add_argument(
            "--manifest-dir-ch1",
            type=Path,
            default=None,
            help="Path to channel 1/B manifest directory.",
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
        group.add_argument(
            "--concatenate-cuts",
            type=str2bool,
            default=False,
            help="Not recommended for dual-channel paired cuts; keep False unless you implement paired concatenation.",
        )
        group.add_argument("--duration-factor", type=float, default=1.0)
        group.add_argument("--gap", type=float, default=1.0)
        group.add_argument("--on-the-fly-feats", type=str2bool, default=False)
        group.add_argument("--shuffle", type=str2bool, default=True)
        group.add_argument("--drop-last", type=str2bool, default=True)
        group.add_argument("--return-cuts", type=str2bool, default=False)
        group.add_argument("--num-workers", type=int, default=2)
        group.add_argument("--enable-spec-aug", type=str2bool, default=True)
        group.add_argument("--spec-aug-time-warp-factor", type=int, default=80)
        group.add_argument(
            "--enable-musan",
            type=str2bool,
            default=False,
            help="Disabled in this dual-channel version unless you implement paired CutMix.",
        )

    @property
    def manifest_dir_ch0(self) -> Path:
        return self.args.manifest_dir_ch0 or self.args.manifest_dir

    @property
    def manifest_dir_ch1(self) -> Path:
        if self.args.manifest_dir_ch1 is None:
            raise ValueError("Please set --manifest-dir-ch1 for dual-channel training.")
        return self.args.manifest_dir_ch1

    def _input_strategy(self):
        if self.args.on_the_fly_feats:
            return OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80)))
        return PrecomputedFeatures()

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
        if self.args.concatenate_cuts:
            logging.warning(
                "--concatenate-cuts is ignored in the simple dual-channel dataset. "
                "Concatenation must be paired across both channels."
            )
        if self.args.enable_musan:
            logging.warning(
                "--enable-musan is ignored in the simple dual-channel dataset. "
                "CutMix must be applied pairwise to both channels."
            )
        if self.smoothconv_fbank_dir is not None:
            raw = getattr(self.args, "use_raw_wav", False)
            return SmoothConvDyadicDataset(
                cuts_ch1, [] if raw else self._input_transforms(train, frame_labels),
                self.args.return_cuts,
                use_raw_wav=raw, sample_rate=getattr(self.args, "sample_rate", 16000),
            )
        return DualChannelK2SpeechRecognitionDataset(
            cuts_ch1=cuts_ch1,
            input_strategy=self._input_strategy(),
            input_transforms=self._input_transforms(train=train),
            return_cuts=self.args.return_cuts,
        )

    def train_dataloaders(
        self,
        cuts_train: Tuple[CutSet, CutSet],
        sampler_state_dict: Optional[Dict[str, Any]] = None,
        cuts_musan: Optional[CutSet] = None,
    ) -> DataLoader:
        
        cuts_ch0, cuts_ch1 = cuts_train
        frame_labels = self.smoothconv_fbank_dir is not None and any(
            "vad_25hz" in cut.custom or "vap_25hz" in cut.custom for cut in cuts_ch0)
        train = self._make_dataset(cuts_ch1, train=True, frame_labels=frame_labels)

        if self.args.bucketing_sampler:
            logging.info("Using DynamicBucketingSampler on paired cut IDs.")
            train_sampler = DynamicBucketingSampler(
                cuts_ch0,
                max_duration=self.args.max_duration,
                shuffle=self.args.shuffle,
                num_buckets=self.args.num_buckets,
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
        cuts_ch0, cuts_ch1 = cuts_valid
        validate = self._make_dataset(cuts_ch1, train=False)
        valid_sampler = DynamicBucketingSampler(
            cuts_ch0,
            max_duration=self.args.max_duration,
            shuffle=False,
        )
        return DataLoader(
            validate,
            sampler=valid_sampler,
            batch_size=None,
            num_workers=self.args.num_workers,
            persistent_workers=False,
        )

    def test_dataloaders(self, cuts: Tuple[CutSet, CutSet]) -> DataLoader:
        cuts_ch0, cuts_ch1 = cuts
        test = self._make_dataset(cuts_ch1, train=False)
        sampler = DynamicBucketingSampler(
            cuts_ch0,
            max_duration=self.args.max_duration,
            shuffle=False,
        )
        return DataLoader(
            test,
            batch_size=None,
            sampler=sampler,
            num_workers=self.args.num_workers,
        )

    def _load_pair(self, split: str) -> Tuple[CutSet, CutSet]:
        if self.smoothconv_fbank_dir is not None:
            targets, partners = load_smoothconv_dyads(self.smoothconv_fbank_dir, split)
            if self.activity_frame_timing is not None:
                directory = (getattr(self.args, "activity_manifest_dir", None)
                             or self.smoothconv_fbank_dir.parent)
                align_activity_labels(targets, directory / f"vad_{split}.jsonl.gz",
                                      self.activity_frame_timing)
            return targets, partners
        filename = f"reazonspeech_cuts_{split}.jsonl.gz"
        logging.info(f"Loading dual-channel {split} cuts")
        cuts_ch0 = load_manifest_lazy(self.manifest_dir_ch0 / filename)
        cuts_ch1 = load_manifest_lazy(self.manifest_dir_ch1 / filename)
        return cuts_ch0, cuts_ch1

    @lru_cache()
    def train_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("train")

    @lru_cache()
    def valid_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("dev")

    @lru_cache()
    def test_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("test")
