"""Decode both tracks and their Turn tokens from a v2 session or stereo WAV.

Use only trusted local training checkpoints (they contain pickled training metadata).
"""

import argparse
import hashlib
from itertools import islice
import json
import logging
from pathlib import Path

import torch
from lhotse import Recording
from torch.utils.data import DataLoader

from data.dual_channel_datamodule import FloorSessions, session_features
from data.tokenizer import Tokenizer
from dual_channel_asr_train import get_model, get_parser as training_parser
from model.beam_search import greedy_search_batch, modified_beam_search
from utils.checkpoint import average_checkpoints, average_checkpoints_with_averaged_model
from model.encoders import resolve_encoder_defaults
from utils.utils import AttributeDict, str2bool


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, default=Path("zipformer/exp_floor_v2"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Explicit single checkpoint")
    source.add_argument("--epoch", type=int, help="Default: latest epoch in exp-dir")
    parser.add_argument("--avg", type=int, default=1)
    parser.add_argument("--use-averaged-model", type=str2bool, default=False,
                        help="Use cumulative model_avg differences over the last --avg epochs")
    parser.add_argument("--lang", type=Path, help="Override the checkpoint tokenizer directory")
    parser.add_argument("--lang-type", choices=["bpe"])
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--split", choices=["dev", "test", "train"], default="test")
    parser.add_argument("--wav", type=Path, help="Decode a single stereo utterance instead of a split")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Decode at most this many utterances")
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


def load_model(args):
    path = select_checkpoint(args)
    logging.info("Loading %s", path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in saved or "turn_token_ids" not in saved:
        raise ValueError("Expected a dual_channel_asr_train.py checkpoint with turn_token_ids")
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
    lang = args.lang or Path(params.get("lang") or "dataprocessing/bpe_v2")
    if params.get("bpe_sha256") and hashlib.sha256((lang / "bpe.model").read_bytes()).hexdigest() != params.bpe_sha256:
        raise ValueError("Tokenizer differs from the checkpoint's bpe.model")
    sp = Tokenizer.load(lang, args.lang_type or params.get("lang_type") or "bpe")
    if sp.get_piece_size() != params.vocab_size or sp.piece_to_id("<blk>") != params.blank_id:
        raise ValueError("Tokenizer size or blank ID differs from the checkpoint")
    if any(sp.id_to_piece(i) != symbol for symbol, i in params.turn_token_ids.items()):
        raise ValueError("Turn vocabulary differs from the checkpoint")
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
    audio = torch.from_numpy(recording.load_audio())
    x = session_features(audio, params.use_raw_wav)
    return {"inputs": x.unsqueeze(0), "input_lens": torch.tensor([x.size(1)]),
            "ids": [args.wav.stem]}


def batches(args, params):
    if args.wav:
        yield wav_batch(args, params)
        return
    dataset = FloorSessions(args.session_dir or Path(params.session_dir), args.split,
                            params.use_raw_wav, augment=False)
    loader = DataLoader(dataset, batch_size=1, num_workers=args.num_workers,
                        collate_fn=dataset.collate)
    yield from islice(loader, args.limit)


def recognize(model, sp, params, args, states, lengths):
    encoded = states.flatten(0, 1)
    lengths = lengths.repeat_interleave(2)
    if args.decoding_method == "ctc":
        paths = model.ctc_output(encoded).argmax(-1)
        tokens = [[t for t in row[:n].unique_consecutive().tolist() if t != params.blank_id]
                  for row, n in zip(paths, lengths.tolist())]
    elif args.decoding_method == "modified_beam_search":
        tokens = modified_beam_search(model, encoded, lengths, beam=args.beam)
    else:
        tokens = greedy_search_batch(model, encoded, lengths)
    return format_tracks(sp, params, tokens)


def format_tracks(sp, params, tokens):
    markers = {i: symbol[1:-1] for symbol, i in params.turn_token_ids.items()}
    texts = sp.decode([[i for i in row if i not in markers] for row in tokens])
    tracks = [
        dict(text=text, marked_text=marked,
             turns=[markers[i] for i in row if i in markers])
        for text, marked, row in zip(texts, sp.decode(tokens), tokens)
    ]
    return [{"tracks": {"A": a, "B": b}} for a, b in zip(tracks[::2], tracks[1::2])]


def decode_batch(model, sp, params, args, batch):
    outputs = model.encode_dual(batch["inputs"].to(args.device), batch["input_lens"].to(args.device))
    results = recognize(model, sp, params, args, outputs["encoder_out"], outputs["lengths"])
    for i, result in enumerate(results):
        yield i, dict(result, final=True)


def edit_distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        prev, row = row, [i]
        for j, other in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (token != other)))
    return row[-1]


@torch.inference_mode()
def run(args, decoder=decode_batch, mode="offline"):
    if args.beam < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("--beam and --limit must be positive")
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
    total = characters = errors = 0
    with (out / "predictions.jsonl").open("w", encoding="utf8") as f:
        for batch in batches(args, params):
            for i, result in decoder(model, sp, params, args, batch):
                result["id"] = batch["ids"][i]
                if result["final"]:
                    total += 1
                    if "supervisions" in batch:
                        for c, channel in enumerate(("A", "B")):
                            ref = batch["supervisions"]["text"][2 * i + c]
                            for marker in params.turn_token_ids:
                                ref = ref.replace(marker, "")
                            track = result["tracks"][channel]
                            track["reference"] = ref
                            ref = "".join(ref.split())
                            characters += len(ref)
                            errors += edit_distance(ref, "".join(track["text"].split()))
                line = json.dumps(result, ensure_ascii=False)
                f.write(line + "\n")
                if args.wav:
                    print(json.dumps(result, ensure_ascii=True), flush=True)
    metrics = dict(sessions=total, reference_characters=characters, character_errors=errors,
                   cer_percent=100 * errors / characters if characters else None)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    logging.info("%s: %s", out, metrics)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run(get_parser().parse_args())
