"""Decode the tagged transcript of each channel from SmoothConv windows or a stereo WAV.

A decoded Turn token closes the current segment in its own lane.
Metrics: CER on the text without tags, and tag error rate on the tag sequences.

Example: python dual_decode.py --exp-dir zipformer/exp --epoch 30 --split test
Use only trusted local training checkpoints (they contain pickled training metadata).
"""

import argparse
import json
import logging
import re
from pathlib import Path, PurePath

import torch
from lhotse import Fbank, FbankConfig, Recording
from lhotse.dataset import SimpleCutSampler
from torch.utils.data import DataLoader

from data.dual_channel_datamodule import SmoothConvWindowDataset, load_smoothconv_windows
from data.tokenizer import Tokenizer
from dataprocessing.preparedata import LANE_TAGS
from dual_channel_asr_train import get_model, get_parser as training_parser
from model.dual_search import search
from model.turn_events import PrefixEvents
from dual_channel_asr_train import activity_frame_timing
from utils.checkpoint import (
    average_checkpoints, average_checkpoints_with_averaged_model, read_checkpoint,
)
from model.encoders import resolve_encoder_defaults
from utils.utils import AttributeDict, str2bool


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, default=Path("zipformer/exp"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Explicit single checkpoint")
    source.add_argument("--epoch", type=int, help="Default: latest epoch in exp-dir")
    parser.add_argument("--avg", type=int, default=1)
    parser.add_argument("--use-averaged-model", type=str2bool, default=False,
                        help="Use cumulative model_avg differences over the last --avg epochs")
    parser.add_argument("--lang", type=Path, help="Override the checkpoint tokenizer directory")
    parser.add_argument("--lang-type", choices=["bpe", "char"])
    parser.add_argument("--smoothconv-fbank-dir", type=Path)
    parser.add_argument("--activity-manifest-dir", type=Path,
                        help="Directory with vad_<split>.jsonl.gz (default: Fbank parent)")
    parser.add_argument("--window-duration", type=float,
                        help="Default: the training window duration")
    parser.add_argument("--window-hop", type=float,
                        help="Default: the window duration (non-overlapping windows)")
    parser.add_argument("--window-snap", type=float, help="Default: the training value")
    parser.add_argument("--split", choices=["dev", "test", "train"], default="test")
    parser.add_argument("--wav", type=Path, help="Decode a single stereo file instead of a split")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-duration", type=float, default=60.0, help="Batch duration in seconds")
    parser.add_argument("--limit", type=int, help="Decode at most this many windows")
    parser.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search", "ctc"],
                        help="Defaults to RNN-T greedy when available, otherwise CTC")
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, help="Encoder input frames per causal chunk")
    parser.add_argument("--left-context-frames", type=int)
    parser.add_argument("--output-dir", type=Path)
    return parser


def select_checkpoint(args):
    if args.avg < 1:
        raise ValueError("--avg must be positive")
    if args.checkpoint is not None:
        if args.avg != 1 or args.use_averaged_model:
            raise ValueError("Use --epoch and --exp-dir for averaging")
        return args.checkpoint
    if args.epoch is None:
        epochs = [int(p.stem[6:]) for p in args.exp_dir.glob("epoch-*.pt")
                  if p.stem[6:].isdigit()]
        if not epochs:
            raise FileNotFoundError(f"No epoch-*.pt under {args.exp_dir}. Specify --checkpoint.")
        args.epoch = max(epochs)
    if args.epoch < args.avg + int(args.use_averaged_model):
        raise ValueError("Not enough epochs for this averaging window")
    return args.exp_dir / f"epoch-{args.epoch}.pt"


def configured_path(value):
    return Path(value.as_posix() if isinstance(value, PurePath) else value)


def load_model(args):
    path = select_checkpoint(args)
    logging.info("Loading %s", path)
    saved = read_checkpoint(path)
    if "model" not in saved:
        raise ValueError("Expected a dual_channel_asr_train.py checkpoint")
    weights = saved.pop("model")
    params = AttributeDict(vars(training_parser().parse_args([])))
    for key in ("optimizer", "scheduler", "grad_scaler", "sampler", "model_avg"):
        saved.pop(key, None)
    params.update(saved)
    resolve_encoder_defaults(params)
    if args.use_averaged_model:
        del weights
        start = args.exp_dir / f"epoch-{args.epoch - args.avg}.pt"
        weights = average_checkpoints_with_averaged_model(start, path)
    elif args.avg > 1:
        del weights
        weights = average_checkpoints(
            [args.exp_dir / f"epoch-{args.epoch - i}.pt" for i in range(args.avg)]
        )
    if not params.get("turn_ids") or "floor_head.weight" not in weights:
        raise ValueError("Expected a v3 dual-channel checkpoint with Event Gate and Floor Head")
    # Training may sample several sizes. Inference must use one deterministic size.
    for key, fallback in (("chunk_size", 32), ("left_context_frames", 256)):
        value = getattr(args, key)
        if value is None:
            choices = [int(x) for x in str(params[key]).split(",")]
            value = fallback if fallback in choices else choices[0]
            if value <= 0 and hasattr(args, "stream_mode"):
                value = fallback
        params[key] = str(value)
    if params.causal and int(params.chunk_size) > 0:
        factors = [int(d) for d in str(params.downsampling_factor).split(",")]
        if any(int(params.chunk_size) % d for d in factors + [2]):
            raise ValueError("Chunk size must be divisible by 2 and all encoder stack factors")
    lang = args.lang or configured_path(params.get("lang") or "dataprocessing/bpe")
    if not lang.is_dir():
        raise FileNotFoundError(f"Tokenizer directory {lang} does not exist; set --lang to its local path")
    sp = Tokenizer.load(lang, args.lang_type or params.get("lang_type") or "bpe")
    if sp.get_piece_size() != params.vocab_size or sp.piece_to_id("<blk>") != params.blank_id:
        raise ValueError("Tokenizer size or blank ID differs from the checkpoint")
    saved_ids = list(params.turn_ids) + [params.segment_id]
    if [sp.id_to_piece(i) for i in saved_ids] != list(LANE_TAGS):
        raise ValueError("Turn vocabulary differs from checkpoint")
    model = get_model(params)
    model.load_state_dict(weights, strict=True)
    model.to(args.device).eval()
    if args.decoding_method is None:
        args.decoding_method = "greedy_search" if model.use_transducer else "ctc"
    if not (model.use_ctc if args.decoding_method == "ctc" else model.use_transducer):
        raise ValueError(f"Checkpoint lacks the head for {args.decoding_method}")
    args.checkpoint_path = path
    return model, sp, params


def wav_batch(args, params):
    recording = Recording.from_file(args.wav)
    if recording.num_channels != 2:
        raise ValueError("--wav requires a stereo file with one speaker per channel")
    rate = params.get("sample_rate", 16000)
    if recording.sampling_rate != rate:
        recording = recording.resample(rate)
    audio = recording.load_audio()
    if params.use_raw_wav:
        x = torch.from_numpy(audio)
    else:
        import numpy as np

        extractor = Fbank(FbankConfig(num_mel_bins=80, sampling_rate=rate))
        if audio.shape[1] < rate // 80:
            audio = np.pad(audio, ((0, 0), (0, rate // 80 - audio.shape[1])))
        x = torch.stack([torch.as_tensor(extractor.extract(lane, rate)) for lane in audio])
    return {"inputs": x.unsqueeze(0), "input_lens": torch.tensor([x.size(1)]),
            "ids": [args.wav.stem]}


def batches(args, params):
    if args.wav:
        yield wav_batch(args, params)
        return
    root = args.smoothconv_fbank_dir or configured_path(
        params.get("smoothconv_fbank_dir") or "dataprocessing/smoothconv_cuts/fbank")
    if not root.is_dir():
        raise FileNotFoundError(f"Fbank directory {root} does not exist; set --smoothconv-fbank-dir to its local path")
    saved_vad_dir = None if args.smoothconv_fbank_dir else params.get("activity_manifest_dir")
    vad_dir = args.activity_manifest_dir or configured_path(saved_vad_dir or root.parent)
    vad_path = vad_dir / f"vad_{args.split}.jsonl.gz"
    if not vad_path.is_file():
        raise FileNotFoundError(f"VAD manifest {vad_path} does not exist; set --activity-manifest-dir")
    window = args.window_duration or params.get("window_duration") or 20.0
    snap = args.window_snap if args.window_snap is not None else params.get("window_snap", 2.0)
    cuts, partners = load_smoothconv_windows(
        root, args.split, vad_path, None,
        window, args.window_hop or window, snap,
        whole_recordings=getattr(args, "continuous", False))
    if args.limit:
        cuts = cuts.subset(first=min(args.limit, len(cuts)))
    dataset = SmoothConvWindowDataset(
        partners, [], False, use_raw_wav=params.use_raw_wav, sample_rate=params.sample_rate,
    )
    sampler = SimpleCutSampler(cuts, max_duration=args.max_duration, shuffle=False)
    yield from DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=args.num_workers)


TAG_PATTERN = re.compile("|".join(map(re.escape, LANE_TAGS)))


def split_tags(text):
    """Return (text without lane tags, tag names in order)."""
    return TAG_PATTERN.sub("", text), [t[1:-1] for t in TAG_PATTERN.findall(text)]


def recognize(model, sp, params, args, out):
    """Decode both lanes from :meth:`forward_dialogue` outputs."""
    tokens, times = search(model, out, args.decoding_method, params.blank_id, args.beam)
    texts = sp.decode(tokens)
    results = []
    for b in range(out["lengths"].numel()):
        lanes = []
        for c in range(2):
            text = texts[2 * b + c]
            plain, turns = split_tags(text)
            lanes.append(dict(text=text, plain_text=plain, turns=turns))
        result = dict(lanes=lanes)
        first, step = activity_frame_timing(params)
        tracker = PrefixEvents(sp)
        by_frame = {}
        for c in range(2):
            idx = 2 * b + c
            for frame, token in zip(times[idx], tokens[idx]):
                by_frame.setdefault(frame, [None, None])[c] = token
        floors = out["floor_logits"][b].float().softmax(-1).transpose(0, 1).tolist()
        end_ms = round((first + (int(out["lengths"][b]) - 1) * step) * 1000)
        for frame, pair in sorted(by_frame.items()):
            stamp = round((first + frame * step) * 1000)
            tracker.observe_turns(stamp, pair, floors[frame], end_ms, frame)
        events = tracker.commit(end_ms)
        result.update(events=events, floor_holder=tracker.floor,
                      asr_delta="".join(e["asr_delta"] for e in events))
        results.append(result)
    return results


def decode_batch(model, sp, params, args, batch):
    out = model.encode_for_inference(batch["inputs"].to(args.device),
                                     batch["input_lens"].to(args.device))
    for i, result in enumerate(recognize(model, sp, params, args, out)):
        yield i, dict(result, final=True)


def cer_units(text):
    """Convert text into CER units; ignore whitespace for character counting."""
    if not isinstance(text, str):
        return list(text)
    return list(text.replace(" ", "").replace("\u3000", ""))


def edit_distance(reference, hypothesis):
    reference = cer_units(reference)
    hypothesis = cer_units(hypothesis)
    row = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        prev, row = row, [i]
        for j, other in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (token != other)))
    return row[-1]


def edit_error_counts(reference, hypothesis):
    """Return (character_errors, insertions, deletions, substitutions)."""
    reference = cer_units(reference)
    hypothesis = cer_units(hypothesis)
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i, token in enumerate(reference, 1):
        for j, other in enumerate(hypothesis, 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (token != other),
            )

    insertions = deletions = substitutions = 0
    i, j = n, m
    while i or j:
        if i and j:
            if reference[i - 1] == hypothesis[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
                i -= 1
                j -= 1
                continue
            if dp[i][j] == dp[i - 1][j - 1] + 1:
                substitutions += 1
                i -= 1
                j -= 1
                continue
        if i and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
            continue
        if j and dp[i][j] == dp[i][j - 1] + 1:
            insertions += 1
            j -= 1
            continue
        break

    character_errors = insertions + deletions + substitutions
    return character_errors, insertions, deletions, substitutions


@torch.inference_mode()
def run(args, decoder=decode_batch, mode="offline"):
    if args.max_duration <= 0 or args.beam < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("--max-duration, --beam and --limit must be positive")
    model, sp, params = load_model(args)
    tag = args.wav.stem if args.wav else args.split
    if not args.wav and args.limit:
        tag += f"-first{args.limit}"
    if mode == "streaming":
        tag += f"-{args.stream_mode}-chunk{params.chunk_size}-left{params.left_context_frames}"
        tag += "-final" if args.final_only else ""
    logging.info("Encoder=%s, input=%s, causal=%s, decoding=%s",
                 params.encoder_type, "wav" if params.use_raw_wav else "fbank",
                 params.causal, args.decoding_method)
    suffix = "avg-model" if args.use_averaged_model else "avg"
    out = args.output_dir or (args.checkpoint_path.parent / mode /
          f"{args.checkpoint_path.stem}-{suffix}-{args.avg}-{args.decoding_method}-{tag}")
    out.mkdir(parents=True, exist_ok=True)
    total = lanes_scored = reference_chars = character_errors = insertions = deletions = substitutions = 0
    decoded_lanes = nonempty_text_lanes = 0
    reference_tags = tag_errors = 0
    predictions = out / "predictions.jsonl"
    logging.info("Writing predictions to %s", predictions.resolve())
    with predictions.open("w", encoding="utf8", buffering=1 if mode == "streaming" else -1) as f:
        batch_source = getattr(args, "batch_source", batches)
        for batch in batch_source(args, params):
            for i, result in decoder(model, sp, params, args, batch):
                result["id"] = batch["ids"][i]
                if result["final"]:
                    total += 1
                    decoded_lanes += len(result["lanes"])
                    nonempty_text_lanes += sum(bool(lane["plain_text"].strip())
                                               for lane in result["lanes"])
                has_reference = "lane_text" in batch
                if has_reference or mode == "streaming":
                    for c, lane in enumerate(result["lanes"]):
                        ref = (batch["lane_text"][2 * i + c]
                               if has_reference and batch["asr_valid"][i, c] else None)
                        if ref is not None:
                            ref = ref.replace("<seg>", "")
                        lane["reference"] = ref
                        if not result["final"] or ref is None:
                            continue
                        ref_plain, ref_turns = split_tags(ref)
                        lanes_scored += 1
                        reference_chars += len(cer_units(ref_plain))
                        errors, I, D, S = edit_error_counts(ref_plain, lane["plain_text"])
                        character_errors += errors
                        insertions += I
                        deletions += D
                        substitutions += S
                        reference_tags += len(ref_turns)
                        tag_errors += edit_distance(ref_turns, lane["turns"])
                line = json.dumps(result, ensure_ascii=False)
                f.write(line + "\n")
                if args.wav or (getattr(args, "print_transcripts", False) and result["final"]):
                    print(line, flush=True)
    metrics = dict(windows=total, decoded_lanes=decoded_lanes, nonempty_text_lanes=nonempty_text_lanes,
                   lanes_scored=lanes_scored, reference_chars=reference_chars,
                   character_errors=character_errors, cer_percent=100 * character_errors / reference_chars if reference_chars else None,
                   I=insertions, D=deletions, S=substitutions,
                   reference_tags=reference_tags, tag_errors=tag_errors,
                   tag_error_percent=100 * tag_errors / reference_tags if reference_tags else None)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    if decoded_lanes and not nonempty_text_lanes:
        logging.warning("All %d final lanes have empty plain_text for checkpoint %s (%s).",
                        decoded_lanes, args.checkpoint_path, args.decoding_method)
    logging.info("%s: %s", out, metrics)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run(get_parser().parse_args())
