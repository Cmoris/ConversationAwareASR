import argparse
import bisect
from collections import defaultdict
import gzip
import inspect
import json
import logging
import math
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

from dataprocessing.annotate_vad_vap import ActivityLabels, IGNORE
from dataprocessing.preparedata import lane_piece, TURN_CLASSES

# Window edges are rounded to 10 ms; segment edges within this distance count as inside.
EDGE_EPS = 0.01


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def snap_time(time, busy, starts, duration, tolerance, margin=0.2):
    """Move a time inside a busy interval to the nearer adjacent silence within tolerance."""
    index = bisect.bisect_right(starts, time) - 1
    if index < 0 or not busy[index][0] < time < busy[index][1]:
        return time
    start, end = busy[index]
    previous_end = busy[index - 1][1] if index > 0 else 0.0
    next_start = busy[index + 1][0] if index + 1 < len(busy) else duration
    # Step into the gap by margin, but never past its midpoint.
    left = max(start - margin, (previous_end + start) / 2)
    right = min(end + margin, (end + next_start) / 2)
    options = [t for t in (left, right) if abs(t - time) <= tolerance]
    return min(options, key=lambda t: abs(t - time)) if options else time


def window_spans(duration, busy, window, hop, tolerance, min_duration=1.0):
    """Sliding windows whose edges are moved out of busy intervals where possible."""
    starts = [start for start, _ in busy]
    spans = []
    for k in range(max(1, math.ceil((duration - window) / hop) + 1)):
        start = 0.0 if k == 0 else snap_time(k * hop, busy, starts, duration, tolerance)
        end = min(duration, snap_time(start + window, busy, starts, duration, tolerance))
        start, end = round(start, 2), math.floor(end * 100) / 100
        if end - start >= min_duration:
            spans.append((start, end))
    return list(dict.fromkeys(spans))


def lane_window_target(pieces, start, end, unexplained):
    """Concatenated lane transcript, and whether ASR is usable for this window.

    A contributing segment cut by a window edge, or IGNORE frames not explained by
    any segment of this lane (redacted speech), make the lane transcript incomplete.
    """
    first, last = math.floor(start * 100), math.ceil(end * 100)
    valid = bool(unexplained[min(last, len(unexplained) - 1)]
                 == unexplained[min(first, len(unexplained) - 1)])
    texts = []
    for piece_start, piece_end, piece in pieces:
        if piece_end <= start + EDGE_EPS or piece_start >= end - EDGE_EPS:
            continue
        if piece_start < start - EDGE_EPS or piece_end > end + EDGE_EPS:
            valid = False
        else:
            texts.append(piece)
    return "".join(texts), valid


def floor_targets(pair, start, end, rate, first, step):
    """Use full-recording annotations, including the holder before the window."""
    decisions = np.arange(start + first, end + 1, step)
    targets = np.full((len(decisions), 2), IGNORE, dtype=np.int64)
    for channel, cut in enumerate(pair):
        seen = set()
        for segment in cut.supervisions:
            finish = round(segment.end * rate)
            if not start < finish <= end or segment.custom.get("turn") not in TURN_CLASSES:
                continue
            index = int(np.searchsorted(decisions, finish))
            if index >= len(decisions):
                continue
            holder = segment.custom.get("floor_holder")
            if index in seen or segment.custom.get("floor_conflict") or holder not in (0, 1):
                targets[index, channel] = IGNORE
            else:
                targets[index, channel] = int(holder != channel)
            seen.add(index)
    return targets.tolist()


def load_smoothconv_windows(feature_dir: Path, split: str, vad_path: Path, frame_timing,
                            window: float, hop: float, tolerance: float,
                            whole_recordings: bool = False) -> Tuple[CutSet, CutSet]:
    """Cut two-speaker recordings into aligned windows with per-lane targets and labels.

    Only recordings with one distinct labelled speaker per physical channel are used.
    The channel 0 window carries custom lane_text, asr_valid, vad_25hz and vap_25hz.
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
            if cut.channel != channel or cut.recording_id in lanes[channel]:
                raise ValueError(f"Invalid or duplicate channel {channel} cut: {cut.id}")
            if cut.start != 0 or abs(cut.duration - cut.recording.duration) > 1e-3:
                raise ValueError(f"{path} must hold full recordings; rerun compute_fbank")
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
            lanes[channel][cut.recording_id] = cut
    recordings = {
        rec_id for rec_id, (left, right) in speakers.items()
        if len(left) == len(right) == 1 and left != right
    }

    vads = {}
    with gzip.open(vad_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["recording_id"] in recordings:
                vads[item["recording_id"]] = item

    windows = ([], [])
    masked = [0, 0]
    for rec_id in sorted(recordings):
        pair = (lanes[0].get(rec_id), lanes[1].get(rec_id))
        if None in pair:
            raise ValueError(f"Missing channel Fbank for {rec_id}")
        if pair[0].num_frames != pair[1].num_frames:
            raise ValueError(f"Unaligned channel Fbanks for {rec_id}")
        item = vads.get(rec_id)
        if item is None:
            raise ValueError(f"No VAD for {rec_id} in {vad_path}")
        rate, num_samples = item["sample_rate"], item["num_samples"]
        vad = np.asarray(item["vad_100hz"], dtype=np.int8).reshape(-1, 2)
        full_frames = num_samples * 100 // rate
        duration = pair[0].duration

        pieces, unexplained, busy = [], [], []
        for channel, cut in enumerate(pair):
            lane = []
            covered = np.zeros(len(vad), dtype=bool)
            for supervision in cut.supervisions:
                covered[math.floor(supervision.start * 100):math.ceil(supervision.end * 100)] = True
                piece = lane_piece(supervision.text or "", supervision.custom.get("turn"),
                                   supervision.custom.get("asr_valid", False))
                if piece is not None:
                    lane.append((supervision.start, supervision.end, piece))
                    busy.append((supervision.start, supervision.end))
            lane.sort(key=lambda p: (p[1], p[0]))
            pieces.append(lane)
            unknown = (vad[:, channel] == IGNORE) & ~covered
            unknown[full_frames:] = False
            # Redacted or unannotated speech is busy too.
            edges = np.flatnonzero(np.diff(np.concatenate(([0], unknown.astype(np.int8), [0]))))
            busy.extend((lo / 100, hi / 100) for lo, hi in zip(edges[::2], edges[1::2]))
            unexplained.append(np.concatenate(([0], np.cumsum(unknown))))
        busy = merge_intervals(busy)

        labels = ActivityLabels(vad, num_samples, rate) if frame_timing else None
        spans = [(0.0, duration)] if whole_recordings else window_spans(
            duration, busy, window, hop, tolerance)
        for start, end in spans:
            texts, valids = zip(*(lane_window_target(pieces[c], start, end, unexplained[c])
                                  for c in (0, 1)))
            custom = {"lane_text": list(texts), "asr_valid": list(valids)}
            if labels is not None:
                first_sample = round(start * rate)
                end_sample = round(end * rate)
                first = round(frame_timing[0] * rate)
                step = round(frame_timing[1] * rate)
                custom.update(labels.for_cut(
                    first_sample, end_sample - first_sample, first, step))
                custom["floor_labels"] = floor_targets(
                    pair, first_sample, end_sample, rate, first, step)
            window_id = rec_id if whole_recordings else f"{rec_id}/{start:.2f}-{end:.2f}"
            for channel, cut in enumerate(pair):
                piece = cut if whole_recordings else cut.truncate(
                    offset=start, duration=end - start, keep_excessive_supervisions=False)
                windows[channel].append(fastcopy(
                    piece, id=window_id, custom=custom if channel == 0 else None))
                masked[channel] += not valids[channel]
    if not windows[0]:
        raise ValueError(f"No eligible two-speaker recordings in {feature_dir / split}")
    logging.info("SmoothConv %s: %d two-speaker recordings, %d windows, ASR masked lanes %s",
                 split, len(recordings), len(windows[0]), masked)
    return CutSet.from_cuts(windows[0]), CutSet.from_cuts(windows[1])


def str2bool(value):
    # Keep data loading independent of the ASR decoder dependencies.
    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if value.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


class SmoothConvWindowDataset:
    """Batches of aligned two-channel windows in physical channel order [0, 1].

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
            # Decode each stereo window once in physical channel order.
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
    """DataModule for dual-channel k2 ASR experiments."""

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
        group.add_argument("--window-duration", type=float, default=20.0,
                           help="SmoothConv training window length in seconds")
        group.add_argument("--window-hop", type=float, default=10.0,
                           help="Nominal shift between SmoothConv window starts")
        group.add_argument("--window-snap", type=float, default=2.0,
                           help="Max seconds a window edge moves to leave a speech segment")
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
        return SmoothConvWindowDataset(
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
        return load_smoothconv_windows(
            self.smoothconv_fbank_dir, split, directory / f"vad_{split}.jsonl.gz",
            self.activity_frame_timing, self.args.window_duration,
            self.args.window_hop, self.args.window_snap,
            whole_recordings=getattr(self.args, "continuous", False))

    @lru_cache()
    def train_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("train")

    @lru_cache()
    def valid_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("dev")

    @lru_cache()
    def test_cuts(self) -> Tuple[CutSet, CutSet]:
        return self._load_pair("test")
