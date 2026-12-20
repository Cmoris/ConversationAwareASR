"""Replay v2 stereo sessions. Prefix hypotheses may change until EOF."""

import logging

import torch

import dual_decode as offline


def get_parser():
    parser = offline.get_parser()
    parser.description = __doc__
    parser.add_argument("--stream-mode", choices=["auto", "cached", "prefix"], default="auto")
    parser.add_argument("--final-only", action="store_true", help="Skip intermediate predictions")
    return parser


def cached_chunks(model, x, params):
    """Yield only the two new track states at each complete 40 ms step."""
    chunk = int(params.chunk_size)
    left = int(params.left_context_frames)
    if chunk != 2 or left <= 0 or left % chunk:
        raise ValueError("Cached session decoding needs a 2-frame chunk and even left context")
    device = x.device
    encoder, frontend = model.encoder, model.encoder_embed
    if params.encoder_type == "zapformer":
        states = encoder.get_init_caches(2, device)
        cache = frontend.get_init_cache(2, device)
    else:
        states = encoder.get_init_states(2, device)
        cache = frontend.get_init_states(2, device)

    n = x.size(2)
    inputs, _ = model._prepare_lanes(x, torch.tensor([n], device=device))
    window = 2 * chunk + 7 + 2 * model.frontend_lookahead
    interaction_cache = None
    positions = torch.arange(-left, chunk, device=device)
    for start in range(0, n, 2 * chunk):
        embedded, lengths, cache = frontend.streaming_forward(
            inputs[:, start:start + window], torch.full((2,), window, device=device), cache
        )
        offset = start // 2
        mask = (positions < -offset).expand(2, -1)
        out, lengths, states = encoder.streaming_forward(
            embedded.transpose(0, 1), lengths, states, mask, position_offset=offset,
        )
        outputs, interaction_cache = model.interact(
            out.transpose(0, 1).unsqueeze(0), lengths[:1], interaction_cache
        )
        end = start + 2 * chunk
        yield end, end == n, outputs["encoder_out"]


def cached_states(model, x, params, *, final_only=False):
    """Accumulate prefixes for RNN-T search, which expects a full encoder sequence."""
    history = []
    for end, final, chunk in cached_chunks(model, x, params):
        history.append(chunk)
        if final or not final_only:
            yield end, final, torch.cat(history, dim=2)


def cached_ctc(model, sp, params, x, final_only):
    """Carry the last raw CTC symbol across packets, separately for A and B."""
    previous = [params.blank_id, params.blank_id]
    tokens = [[], []]
    for end, final, chunk in cached_chunks(model, x, params):
        paths = model.ctc_output(chunk[0]).argmax(-1).tolist()
        for channel, path in enumerate(paths):
            for token in path:
                if token != previous[channel] and token != params.blank_id:
                    tokens[channel].append(token)
                previous[channel] = token
        if final or not final_only:
            result, = offline.format_tracks(sp, params, tokens)
            yield dict(result, final=final, input_frames=end, stream_mode="cached")


def decode_batch(model, sp, params, args, batch):
    cached = params.causal and not params.use_raw_wav
    if args.stream_mode == "cached" and not cached:
        raise ValueError("Cached mode requires a causal Fbank checkpoint. Use --stream-mode prefix.")
    cached = cached and args.stream_mode != "prefix"
    step = int(params.chunk_size)
    if step <= 0:
        raise ValueError("Streaming requires a positive --chunk-size, e.g. 2")
    if params.use_raw_wav:
        for _, _, stride in params.feature_enc_layers:
            step *= stride
    else:
        step *= 2

    for i, n in enumerate(batch["input_lens"].tolist()):
        x = batch["inputs"][i:i + 1, :, :n].to(args.device)
        if cached and args.decoding_method == "ctc":
            for result in cached_ctc(model, sp, params, x, args.final_only):
                yield i, result
        elif cached:
            for end, final, history in cached_states(model, x, params, final_only=args.final_only):
                lengths = torch.tensor([history.size(2)], device=x.device)
                result, = offline.recognize(model, sp, params, args, history, lengths)
                yield i, dict(result, final=final, input_frames=end, stream_mode="cached")
        else:
            ends = [n] if args.final_only else range(step, n + step, step)
            for end in ends:
                end = min(n, end)
                encoded = model.encode_dual(
                    x[:, :, :end], torch.tensor([end], device=x.device)
                )
                result, = offline.recognize(
                    model, sp, params, args, encoded["encoder_out"], encoded["lengths"]
                )
                unit = "input_samples" if params.use_raw_wav else "input_frames"
                yield i, dict(result, final=end == n, stream_mode="prefix", **{unit: end})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    offline.run(get_parser().parse_args(), decoder=decode_batch, mode="streaming")
