"""Stream paired ASR and confirmed Turn events from recordings or a stereo WAV."""

import logging
from argparse import BooleanOptionalAction

import torch

import dual_decode as offline
from dual_channel_asr_train import activity_frame_timing
from dual_metrics import FrameScores
from model.dual_stream import StreamRecognition, StrictStreamingSession, acoustic_caches


def get_parser():
    parser = offline.get_parser()
    parser.description = __doc__
    parser.add_argument("--stream-mode", choices=["auto", "cached", "prefix"], default="auto")
    parser.add_argument("--default-checkpoint", help="Checkpoint filename under --exp-dir when no epoch or averaging is requested")
    parser.add_argument("--final-only", action=BooleanOptionalAction, default=False,
                        help="Skip intermediate predictions")
    parser.add_argument("--print-transcripts", action="store_true",
                        help="Print each final dataset prediction JSON line to stdout")
    parser.add_argument("--continuous", action=BooleanOptionalAction, default=None,
                        help="Replay entire recordings (default for window checkpoints, off for segments)")
    parser.set_defaults(batch_source=batches)
    return parser


def encoder_chunks(model, x, params):
    """Yield (consumed Fbank frames, final, new lanes (1, 2, U, C)).

    x is (1, 2, T, F); the two channels are streamed as a batch of two.
    """
    device = x.device
    chunk = int(params.chunk_size)
    left = int(params.left_context_frames)
    if chunk <= 0 or left <= 0 or left % chunk:
        raise ValueError("Cached decoding requires positive chunk size and a positive "
                         "left context divisible by chunk size, e.g. 32 and 256")
    encoder, frontend = model.encoder, model.encoder_embed
    cache, states = acoustic_caches(model, params.encoder_type, device)

    n = x.size(2)
    # Legacy causal Zipformer checkpoints use a symmetric ConvNeXt frontend.
    total = (max(9, n) - 7) // 2
    right = frontend.convnext.right_pad if params.encoder_type == "zipformer" else 0
    window = 2 * (chunk + right) + 7
    for offset in range(0, total, chunk):
        start = 2 * offset
        end = min(start + window, n)
        valid = min(chunk, total - offset)
        final = offset + valid == total
        if end - start == window:
            inputs = x[0, :, start:end]
            embedded, _, cache = frontend.streaming_forward(
                inputs, torch.tensor([window, window], device=device), cache
            )
        else:
            # At EOF use the frontend's own right boundary padding. Extra
            # synthetic Fbank frames would change its convolution outputs.
            inputs, lens = model._prepare_encoder_input(x, torch.tensor([n], device=device))
            all_frames, _ = frontend(inputs, lens)
            embedded = all_frames[:, offset:offset + valid]
        # Keep a short final chunk unpadded: the encoder repeats its last frame
        # when downsampling, whereas zero padding would leak into valid frames.
        positions = torch.arange(-left, valid, device=device)
        mask = (positions < -offset).unsqueeze(0).expand(2, -1)
        out, lengths, states = encoder.streaming_forward(
            embedded.transpose(0, 1), torch.tensor([valid, valid], device=device),
            states, mask, position_offset=offset,
        )
        yield n if final else end, final, out[:int(lengths[0])].transpose(0, 1).unsqueeze(0)


def cached_states(model, x, params):
    """Accumulated encoder output for the legacy beam preview and cache tests."""
    history = []
    for end, final, lanes in encoder_chunks(model, x, params):
        history.append(lanes)
        if end < x.size(2) or final:
            yield end, final, torch.cat(history, dim=2)


def batches(args, params):
    if args.wav and params.get("strict_streaming"):
        yield {"audio_path": args.wav, "ids": [args.wav.stem]}
    else:
        yield from offline.batches(args, params)


def packet_results(packets, tokenizer, final_only, partial_deltas=False):
    transcripts = [[], []]
    pending = []
    for packet in packets:
        token_deltas = packet.pop("token_deltas")
        for history, tokens in zip(transcripts, token_deltas):
            history.extend(tokens)
        if final_only:
            pending.extend(packet["events"])
            if not packet["final"]:
                continue
            packet["events"] = pending
            packet["asr_delta"] = "".join(event["asr_delta"] for event in pending)
        delta = partial_deltas and not packet["final"]
        lanes = []
        for text in tokenizer.decode(token_deltas if delta else transcripts):
            plain, turns = offline.split_tags(text)
            lanes.append(dict(text=text, plain_text=plain, turns=turns))
        if delta:
            packet["lanes_are_deltas"] = True
        yield dict(packet, lanes=lanes)


def strict_packets(model, sp, params, args, batch, index, frame_sink=None):
    session = StrictStreamingSession(
        model, sp, params, args.decoding_method, frame_sink)
    if "audio_path" in batch:
        import soundfile as sf

        with sf.SoundFile(batch["audio_path"]) as stream:
            if stream.samplerate != 16000 or stream.channels != 2:
                raise ValueError("Strict WAV decoding requires 16 kHz stereo input")
            begin = 0
            while begin < stream.frames:
                samples = stream.read(1280, dtype="float32", always_2d=True).T
                end = begin + samples.shape[1]
                result = session.push_audio(samples, final=end == stream.frames, start_sample=begin)
                yield dict(result, input_samples=end, stream_mode="strict")
                begin = end
            if not stream.frames:
                yield dict(session.push_audio(torch.empty(2, 0), final=True),
                           input_samples=0, stream_mode="strict")
        return
    n = int(batch["input_lens"][index])
    duration = int(batch.get("duration_ms", [n * 10] * (index + 1))[index])
    x = batch["inputs"][index, :, :n]
    start = 0
    for clock in range(80, duration + 80, 80):
        final = clock >= duration
        end = n if final else max(start, min(n, (clock * 2 - 15) // 20))
        result = session.push_features(x[:, start:end], min(clock, duration), final=final)
        yield dict(result, input_frames=end, stream_mode="strict")
        start = end


def cached_packets(model, sp, params, args, x, frame_sink=None):
    recognizer = StreamRecognition(
        model, sp, args.decoding_method, params.blank_id,
        1000 * activity_frame_timing(params)[0], frame_sink)
    tokens = [[], []]
    for end, final, lanes in encoder_chunks(model, x, params):
        now = round(end * 10 + 7.5)
        for pending, emitted in zip(tokens, recognizer.advance(lanes, now)):
            pending.extend(emitted)
        if end == x.size(2) and not final:
            continue
        yield dict(recognizer.commit(now), final=final, emitted_ms=now,
                   input_frames=end, stream_mode="cached", token_deltas=tokens)
        tokens = [[], []]


def preview(result, final):
    # Recomputed prefixes can change. Never commit their events twice.
    if not final and "events" in result:
        result.update(events=[], asr_delta="", floor_holder=None)
    return result


def decode_batch(model, sp, params, args, batch, metrics=None):
    if params.get("strict_streaming"):
        if args.stream_mode == "prefix" or args.decoding_method == "modified_beam_search":
            raise ValueError("Strict streaming uses incremental CTC or RNN-T greedy decoding")
        for i in range(len(batch["ids"])):
            scores = FrameScores() if metrics is not None and metrics.has_frame_labels(batch) else None
            packets = strict_packets(model, sp, params, args, batch, i, scores.add if scores else None)
            for result in packet_results(packets, sp, args.final_only, partial_deltas=True):
                if scores and result["final"]:
                    scores.finish(metrics, batch, i)
                yield i, result
        return
    cached = params.causal and not params.use_raw_wav
    if args.stream_mode == "cached" and not cached:
        raise ValueError("Cached mode requires a causal Fbank checkpoint. Use --stream-mode prefix.")
    cached = cached and args.stream_mode != "prefix"
    step = int(params.chunk_size)
    if step <= 0:
        raise ValueError("Streaming requires a positive --chunk-size, e.g. 32")
    if params.use_raw_wav:
        for _, _, stride in params.feature_enc_layers:
            step *= stride
    else:
        step *= 2

    for i, n in enumerate(batch["input_lens"].tolist()):
        x = batch["inputs"][i:i + 1, :, :n].to(args.device)
        if cached and args.decoding_method != "modified_beam_search":
            scores = FrameScores() if metrics is not None and metrics.has_frame_labels(batch) else None
            packets = cached_packets(model, sp, params, args, x, scores.add if scores else None)
            for result in packet_results(packets, sp, args.final_only):
                if scores and result["final"]:
                    scores.finish(metrics, batch, i)
                yield i, result
        elif cached:
            for end, final, history in cached_states(model, x, params):
                if args.final_only and not final:
                    continue
                lengths = torch.tensor([history.size(2)], device=x.device)
                encoded = model.forward_dialogue(history, lengths)
                if final and metrics is not None:
                    metrics.score_frames(batch, i, encoded)
                result, = offline.recognize(model, sp, params, args, encoded)
                yield i, dict(preview(result, final), final=final, input_frames=end, stream_mode="cached")
        else:
            ends = [n] if args.final_only else range(step, n + step, step)
            for end in ends:
                end = min(n, end)
                encoded = model.encode_for_inference(
                    x[:, :, :end], torch.tensor([end], device=x.device)
                )
                result, = offline.recognize(model, sp, params, args, encoded)
                if end == n and metrics is not None:
                    metrics.score_frames(batch, i, encoded)
                unit = "input_samples" if params.use_raw_wav else "input_frames"
                yield i, dict(preview(result, end == n), final=end == n, stream_mode="prefix", **{unit: end})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    offline.run(get_parser().parse_args(), decoder=decode_batch, mode="streaming")
