"""Decode target-speaker ASR and turn labels from SmoothConv pairs or a stereo WAV.

Example: python dual_decode.py --exp-dir zipformer/exp --epoch 30 --split test
Use only trusted local training checkpoints (they contain pickled training metadata).
"""

import argparse
import json
import logging
from pathlib import Path

import torch
from lhotse import Fbank, FbankConfig, Recording
from lhotse.dataset import SimpleCutSampler
from torch.utils.data import DataLoader

from data.dual_channel_datamodule import SmoothConvDyadicDataset, load_smoothconv_dyads
from data.tokenizer import Tokenizer
from dual_channel_asr_train import get_model, get_parser as training_parser
from model.beam_search import greedy_search_batch, modified_beam_search
from utils.checkpoint import average_checkpoints, average_checkpoints_with_averaged_model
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
    parser.add_argument("--split", choices=["dev", "test", "train"], default="test")
    parser.add_argument("--wav", type=Path, help="Decode a single stereo utterance instead of a split")
    parser.add_argument("--target-channel", type=int, choices=[0, 1], default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-duration", type=float, default=60.0, help="Batch duration in seconds")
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
    if "model" not in saved or "turn_label_names" not in saved:
        raise ValueError("Expected a dual_channel_asr_train.py checkpoint with turn_label_names")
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
    lang = args.lang or Path(params.get("lang") or "dataprocessing/bpe")
    sp = Tokenizer.load(lang, args.lang_type or params.get("lang_type") or "bpe")
    if sp.get_piece_size() != params.vocab_size or sp.piece_to_id("<blk>") != params.blank_id:
        raise ValueError("Tokenizer size or blank ID differs from the checkpoint")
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
    audio = recording.load_audio()[[args.target_channel, 1 - args.target_channel]]
    if params.use_raw_wav:
        x = torch.from_numpy(audio)
    else:
        import numpy as np

        extractor = Fbank(FbankConfig(num_mel_bins=80, sampling_rate=rate))
        if audio.shape[1] < rate // 80:
            audio = np.pad(audio, ((0, 0), (0, rate // 80 - audio.shape[1])))
        x = torch.stack([torch.as_tensor(extractor.extract(lane, rate)) for lane in audio])
    return {"inputs": x.unsqueeze(0), "input_lens": torch.tensor([x.size(1)]),
            "target_channel": [args.target_channel], "ids": [args.wav.stem]}


def batches(args, params):
    if args.wav:
        yield wav_batch(args, params)
        return
    root = args.smoothconv_fbank_dir or Path(params.get("smoothconv_fbank_dir")
                                             or "dataprocessing/smoothconv_cuts/fbank")
    targets, partners = load_smoothconv_dyads(root, args.split)
    if args.limit:
        targets = targets.subset(first=min(args.limit, len(targets)))
    dataset = SmoothConvDyadicDataset(
        partners, [], True, use_raw_wav=params.use_raw_wav, sample_rate=params.sample_rate,
    )
    sampler = SimpleCutSampler(targets, max_duration=args.max_duration, shuffle=False)
    for batch in DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=args.num_workers):
        batch["ids"] = [cut.id for cut in batch["supervisions"]["cut"]]
        yield batch


def recognize(model, sp, params, args, encoded, lengths, logits):
    if args.decoding_method == "ctc":
        paths = model.ctc_output(encoded).argmax(-1)
        tokens = [[t for t in row[:n].unique_consecutive().tolist() if t != params.blank_id]
                  for row, n in zip(paths, lengths.tolist())]
    elif args.decoding_method == "modified_beam_search":
        tokens = modified_beam_search(model, encoded, lengths, beam=args.beam)
    else:
        tokens = greedy_search_batch(model, encoded, lengths)
    texts = sp.decode(tokens)
    probabilities = logits.float().softmax(-1).tolist()
    return [
        dict(text=text, turn=params.turn_label_names[turn_id],
             turn_probabilities=dict(zip(params.turn_label_names, prob)))
        for text, turn_id, prob in zip(texts, logits.argmax(-1).tolist(), probabilities)
    ]


def decode_batch(model, sp, params, args, batch):
    encoded = model.encode_for_inference(batch["inputs"].to(args.device),
                                         batch["input_lens"].to(args.device))
    for i, result in enumerate(recognize(model, sp, params, args, *encoded)):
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
    if args.max_duration <= 0 or args.beam < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("--max-duration, --beam and --limit must be positive")
    model, sp, params = load_model(args)
    tag = f"{args.wav.stem}-ch{args.target_channel}" if args.wav else args.split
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
    total = correct = turns = words = errors = 0
    confusion = {label: dict.fromkeys(params.turn_label_names, 0) for label in params.turn_label_names}
    with (out / "predictions.jsonl").open("w", encoding="utf8") as f:
        for batch in batches(args, params):
            for i, result in decoder(model, sp, params, args, batch):
                result.update(id=batch["ids"][i], target_channel=int(batch["target_channel"][i]))
                if result["final"]:
                    total += 1
                    if "supervisions" in batch:
                        if batch["asr_valid"][i]:
                            ref = batch["supervisions"]["text"][i]
                            result["reference"] = ref
                            words += len(ref.split())
                            errors += edit_distance(ref.split(), result["text"].split())
                        label = int(batch["turn_label_id"][i])
                        if label != -100:
                            result["reference_turn"] = params.turn_label_names[label]
                            confusion[result["reference_turn"]][result["turn"]] += 1
                            turns += 1
                            correct += int(result["turn"] == result["reference_turn"])
                line = json.dumps(result, ensure_ascii=False)
                f.write(line + "\n")
                if args.wav:
                    print(line, flush=True)
    metrics = dict(utterances=total, reference_words=words, word_errors=errors,
                   wer_percent=100 * errors / words if words else None,
                   turn_count=turns, turn_correct=correct,
                   turn_accuracy=correct / turns if turns else None,
                   turn_confusion=confusion if turns else None)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    logging.info("%s: %s", out, metrics)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run(get_parser().parse_args())
