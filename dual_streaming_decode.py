"""Chunked two-lane ASR decoding with turn tags. Partial hypotheses may be revised.

Causal Fbank encoders reuse their caches, running both channels as a batch of
two. The causal cross-channel interaction and the ASR hypotheses are
recomputed over the accumulated encoder history for every emitted prefix. For
waveform group normalization or non-causal checkpoints, replay the observed
prefix without future samples. This script simulates arrivals from cuts/files.
"""

import logging

import torch

import dual_decode as offline


def get_parser():
    parser = offline.get_parser()
    parser.description = __doc__
    parser.add_argument("--stream-mode", choices=["auto", "cached", "prefix"], default="auto")
    parser.add_argument("--final-only", action="store_true", help="Skip intermediate predictions")
    return parser


def cached_states(model, x, params):
    """Yield (consumed Fbank frames, final, accumulated lanes (1, 2, U, C)).

    x is (1, 2, T, F); the two channels are streamed as a batch of two.
    """
    device = x.device
    chunk = int(params.chunk_size)
    left = int(params.left_context_frames)
    if chunk <= 0 or left <= 0 or left % chunk:
        raise ValueError("Cached decoding requires positive chunk size and a positive "
                         "left context divisible by chunk size, e.g. 32 and 256")
    encoder, frontend = model.encoder, model.encoder_embed
    zap = params.encoder_type == "zapformer"
    if zap:
        states = encoder.get_init_caches(2, device)
        cache = frontend.get_init_cache(2, device)
    else:
        states = encoder.get_init_states(2, device)
        cache = frontend.get_init_states(2, device)

    n = x.size(2)
    # Both frontends reduce T to (T-7)//2. Zipformer additionally looks
    # ahead three projected frames for the ConvNeXt depthwise convolution.
    total = (max(9, n) - 7) // 2
    window = 2 * chunk + (7 if zap else 13)
    history = []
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
        history.append(out[:int(lengths[0])].transpose(0, 1))
        # Zipformer lookahead can reach EOF just before a final short chunk.
        if end < n or final:
            yield n if final else end, final, torch.cat(history, dim=1).unsqueeze(0)


def decode_batch(model, sp, params, args, batch):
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
        if cached:
            for end, final, history in cached_states(model, x, params):
                if args.final_only and not final:
                    continue
                lengths = torch.tensor([history.size(2)], device=x.device)
                encoded = model.forward_dialogue(history, lengths)
                result, = offline.recognize(model, sp, params, args, encoded)
                yield i, dict(result, final=final, input_frames=end, stream_mode="cached")
        else:
            ends = [n] if args.final_only else range(step, n + step, step)
            for end in ends:
                end = min(n, end)
                encoded = model.encode_for_inference(
                    x[:, :, :end], torch.tensor([end], device=x.device)
                )
                result, = offline.recognize(model, sp, params, args, encoded)
                unit = "input_samples" if params.use_raw_wav else "input_frames"
                yield i, dict(result, final=end == n, stream_mode="prefix", **{unit: end})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    offline.run(get_parser().parse_args(), decoder=decode_batch, mode="streaming")
