"""Build a matched acoustic frontend, time-major encoder and task input dimension."""

from typing import NamedTuple

from torch import nn

from .config import _ints, resolve_encoder_defaults


class EncoderParts(NamedTuple):
    frontend: nn.Module
    encoder: nn.Module
    output_dim: int


def build_encoder(params) -> EncoderParts:
    resolve_encoder_defaults(params)
    if params.get("strict_streaming"):
        if (not params.causal
                or params.get("use_raw_wav") or _ints(params.chunk_size) != (2,)
                or params.get("sample_rate", 16000) != 16000
                or any(factor not in (1, 2) for factor in _ints(params.downsampling_factor))):
            raise ValueError("Strict streaming requires causal 16 kHz Fbank input, "
                             "chunk size 2, and stack downsampling factors 1 or 2")
        if any(context <= 0 or context % 2 for context in _ints(params.left_context_frames)):
            raise ValueError("Strict streaming requires positive even acoustic left contexts")
        if ((params.get("use_local_context") and params.interaction_left_context <= 0)
                or (params.get("use_long_context") and params.long_context_pool > 0
                    and params.long_context_blocks <= 0)):
            raise ValueError("Strict streaming requires bounded dialogue history")
    if params.encoder_type == "zapformer":
        return _build_zapformer(params)
    return _build_zipformer(params)


def _waveform_projection(params, output_dim):
    from .zipformer import LinearSubsampling

    # Waveform convolutions already reduce 16 kHz samples to 50 frames/s.
    # Each channel is encoded separately, so the projection sees one lane.
    return LinearSubsampling(params.feature_enc_layers[-1][0], output_dim)


def _build_zipformer(params):
    from ..scaling import ScheduledFloat
    from .zipformer import Conv2dSubsampling, Zipformer2

    dims = _ints(params.encoder_dim)
    if params.get("use_raw_wav"):
        frontend = _waveform_projection(params, dims[0])
    else:
        frontend = Conv2dSubsampling(
            in_channels=params.feature_dim,
            out_channels=dims[0],
            causal=params.get("strict_streaming", False),
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        )
    encoder = Zipformer2(
        output_downsampling_factor=2,
        positional_embedding=params.get("positional_embedding", "relative"),
        partial_rotary_factor=params.get("partial_rotary_factor", 1.0),
        position_base=params.get("position_base", 10000.0),
        downsampling_factor=_ints(params.downsampling_factor),
        num_encoder_layers=_ints(params.num_encoder_layers),
        encoder_dim=_ints(params.encoder_dim),
        encoder_unmasked_dim=_ints(params.encoder_unmasked_dim),
        query_head_dim=_ints(params.query_head_dim),
        pos_head_dim=_ints(params.pos_head_dim),
        value_head_dim=_ints(params.value_head_dim),
        pos_dim=params.pos_dim,
        num_heads=_ints(params.num_heads),
        feedforward_dim=_ints(params.feedforward_dim),
        cnn_module_kernel=_ints(params.cnn_module_kernel),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=params.causal,
        chunk_size=_ints(params.chunk_size),
        left_context_frames=_ints(params.left_context_frames),
    )
    return EncoderParts(frontend, encoder, max(dims))


def _build_zapformer(params):
    from .zapformer.subsampling import Conv2dSubsampling
    from .zapformer.zapformer import Zapformer

    embed_dim = params.base_dim * params.embed_multiple
    factors = _ints(params.downsampling_factor)
    padding = max(2, max(factors))
    if padding % 2 or any(n <= 0 or padding % n for n in factors):
        raise ValueError("Zapformer padding factor must be even and divisible by all stack factors")
    if params.get("use_raw_wav"):
        frontend = _waveform_projection(params, embed_dim)
    else:
        frontend = Conv2dSubsampling(
            in_channels=params.feature_dim, out_channels=embed_dim, causal=params.causal,
        )
    encoder = Zapformer(
        input_dim=embed_dim,
        output_downsampling_factor=2,
        positional_embedding=params.get("positional_embedding", "relative"),
        partial_rotary_factor=params.get("partial_rotary_factor", 1.0),
        position_base=params.get("position_base", 10000.0),
        downsampling_factor=factors,
        num_encoder_layers=_ints(params.num_encoder_layers),
        encoder_dim=_ints(params.encoder_dim),
        query_head_dim=_ints(params.query_head_dim),
        value_head_dim=_ints(params.value_head_dim),
        pos_head_dim=_ints(params.pos_head_dim),
        num_heads=_ints(params.num_heads),
        feedforward_multiple=_ints(params.feedforward_multiple),
        conv_params=_ints(params.conv_params),
        causal=params.causal,
        chunk_size=_ints(params.chunk_size),
        left_context_frames=_ints(params.left_context_frames),
    )
    # Zapformer concatenates adjacent frontend-width frames at the output.
    return EncoderParts(frontend, encoder, embed_dim * encoder.output_downsampling_factor)
