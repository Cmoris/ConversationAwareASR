#!/usr/bin/env python3
# Copyright    2023  The University of Electro-Communications  (Author: Teo Wen Shen)  # noqa
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import gzip
from importlib.util import find_spec
from itertools import islice
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Tuple

import numpy as np
import torch

# fmt: off
from lhotse import (  # See the following for why LilcomChunkyWriter is preferred; https://github.com/k2-fsa/icefall/pull/404; https://github.com/lhotse-speech/lhotse/pull/527
    CutSet,
    Fbank,
    FbankConfig,
    LilcomChunkyWriter,
    RecordingSet,
    SupervisionSet,
)
from lhotse.cut import MonoCut, MultiCut
from lhotse.features.io import NumpyFilesWriter

# fmt: on

# Torch's multithreaded behavior needs to be disabled or
# it wastes a lot of CPU and slow things down.
# Do this outside of main() in case it needs to take effect
# even when we are not invoking the main (e.g. when spawning subprocesses).
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

SPLITS = ("train", "dev", "test")


def store_channels(cuts, output_dir, extractor, writer_type):
    """Write one MonoCut per available physical channel, with shared cut IDs."""
    if output_dir.exists():
        raise FileExistsError(f"Feature output already exists: {output_dir}")
    # With the default 25 ms window and 10 ms shift, half a window supplies
    # enough samples for reflection while still yielding exactly one frame.
    min_samples = round(extractor.config.frame_length * extractor.config.sampling_rate / 2)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp_dir:
        staging = Path(temp_dir) / output_dir.name
        staging.mkdir()
        manifests = {}
        count = 0
        with ExitStack() as stack:
            storage = stack.enter_context(writer_type(staging / "feats"))
            storage_path = output_dir / Path(storage.storage_path).relative_to(staging)
            for cut in cuts:
                channels = [cut.channel] if isinstance(cut.channel, int) else cut.channel
                if cut.sampling_rate != extractor.config.sampling_rate:
                    cut = cut.resample(extractor.config.sampling_rate)
                # Decode once, then pass a single waveform to Fbank each time.
                samples = cut.load_audio()
                if samples.shape[0] != len(channels):
                    raise ValueError(f"{cut.id}: audio and manifest channel counts differ")
                if samples.shape[1] < min_samples:
                    samples = np.pad(samples, ((0, 0), (0, min_samples - samples.shape[1])))
                for index, channel in enumerate(channels):
                    features = extractor.extract_from_samples_and_store(
                        samples[index:index + 1], storage, cut.sampling_rate,
                        offset=cut.start, channel=channel,
                    )
                    mono = MonoCut(
                        id=cut.id,
                        start=cut.start,
                        duration=cut.duration,
                        channel=channel,
                        recording=cut.recording,
                        features=replace(features, storage_path=str(storage_path)),
                        supervisions=[s for s in cut.supervisions if s.channel == channel],
                        custom=cut.custom,
                    )
                    if channel not in manifests:
                        manifests[channel] = stack.enter_context(gzip.open(
                            staging / f"channel_{channel}.jsonl.gz", "wt", encoding="utf-8"
                        ))
                    manifests[channel].write(json.dumps(mono.to_dict(), ensure_ascii=True) + "\n")
                count += 1
                if count % 1000 == 0:
                    logging.info("%s: extracted %d cuts", output_dir.name, count)
        staging.rename(output_dir)
    logging.info("%s: wrote %d cuts across channels %s", output_dir.name, count, sorted(manifests))


def recording_cuts(manifest_dir, split):
    """One full-length cut per two-channel recording with all its supervisions.

    Training windows are cut from these at load time, so the window length can
    change without recomputing features.
    """
    by_recording = defaultdict(list)
    for supervision in SupervisionSet.from_file(manifest_dir / f"supervisions_{split}.jsonl.gz"):
        by_recording[supervision.recording_id].append(supervision)
    for recording in RecordingSet.from_file(manifest_dir / f"recordings_{split}.jsonl.gz"):
        if sorted(recording.channel_ids) != [0, 1]:
            continue
        yield MultiCut(
            id=recording.id, start=0.0, duration=recording.duration, channel=[0, 1],
            recording=recording,
            supervisions=sorted(by_recording[recording.id], key=lambda s: (s.start, s.channel)),
        )


def make_cutset_blueprints(
    manifest_dir: Path,
) -> List[Tuple[str, CutSet]]:
    cut_sets = []

    for part in ["test", "dev", "train"]:
        logging.info(f"Creating {part} cuts.")

        recordings = RecordingSet.from_file(
            manifest_dir / f"recordings_{part}.jsonl.gz"
        )
        supervisions = SupervisionSet.from_file(
            manifest_dir / f"supervisions_{part}.jsonl.gz"
        )

        cuts = CutSet.from_manifests(
            recordings=recordings,
            supervisions=supervisions,
        )

        # 关键：把一整条 recording-level cut 切成 supervision-level cuts
        cuts = cuts.trim_to_supervisions()

        cut_sets.append((part, cuts))

    return cut_sets


def get_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-m", "--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="SmoothConv output (default: MANIFEST_DIR/fbank)")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--limit", type=int, help="Maximum cuts per split for a smoke run")
    parser.add_argument("--storage", choices=("auto", "lilcom", "numpy"), default="auto")
    return parser.parse_args()


def main():
    args = get_args()

    extractor = Fbank(FbankConfig(num_mel_bins=80))
    num_jobs = min(16, os.cpu_count() or 1)

    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"

    logging.basicConfig(format=formatter, level=logging.INFO)

    smoothconv = {
        split: args.manifest_dir / f"smoothconv_cuts_{split}.jsonl.gz" for split in SPLITS
    }
    if any(path.is_file() for path in smoothconv.values()):
        output = (args.output_dir or args.manifest_dir / "fbank").resolve()
        use_lilcom = args.storage == "lilcom" or (
            args.storage == "auto" and find_spec("lilcom") is not None
        )
        writer_type = LilcomChunkyWriter if use_lilcom else NumpyFilesWriter
        logging.info("Using %s storage", writer_type.name)
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        for split in args.splits:
            if not smoothconv[split].is_file():
                raise FileNotFoundError(smoothconv[split])
        for split in args.splits:
            cuts = recording_cuts(args.manifest_dir, split)
            store_channels(islice(cuts, args.limit), output / split, extractor, writer_type)
        return

    if args.output_dir is not None or tuple(args.splits) != SPLITS or args.limit is not None or args.storage != "auto":
        raise ValueError("--output-dir, --splits, --limit and --storage require SmoothConv cuts")

    if (args.manifest_dir / ".speech-fbank.done").exists():
        logging.info(
            "Previous fbank computed for ReazonSpeech found. "
            f"Delete {args.manifest_dir / '.reazonspeech-fbank.done'} to allow recomputing fbank."
        )
        return
    else:
        cut_sets = make_cutset_blueprints(args.manifest_dir)
        for part, cut_set in cut_sets:
            logging.info(f"Processing {part}")
            cut_set = cut_set.compute_and_store_features(
                extractor=extractor,
                num_jobs=num_jobs,
                storage_path=(Path(args.manifest_dir).resolve() / f"feats_{part}").as_posix(),
                storage_type=LilcomChunkyWriter,
            )
            cut_set.to_file(args.manifest_dir / f"reazonspeech_cuts_{part}.jsonl.gz")

        logging.info("All fbank computed for Speech.")
        (args.manifest_dir / ".speech-fbank.done").touch()


if __name__ == "__main__":
    main()
