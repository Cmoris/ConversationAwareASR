"""Command-line settings and recipe-specific encoder defaults."""

# Keep CLI overrides independent of the order of --encoder-type and other flags.
_DEFAULTS = {
    "zipformer": dict(
        num_encoder_layers="2,2,3,4,3,2", downsampling_factor="1,2,4,8,4,2",
        encoder_dim="192,256,384,512,384,256", num_heads="4,4,4,8,4,4",
        query_head_dim="32", value_head_dim="12",
    ),
    "zapformer": dict(
        num_encoder_layers="6,8,20,8", downsampling_factor="1,2,4,2",
        num_heads="4", query_head_dim="64", value_head_dim="96",
    ),
}


def add_encoder_arguments(parser):
    parser.add_argument("--encoder-type", choices=tuple(_DEFAULTS), default="zipformer")
    parser.add_argument(
        "--positional-embedding", choices=("relative", "rope", "absolute"),
        default="relative", help="Native relative scores, rotary Q/K or sinusoidal input positions.",
    )
    parser.add_argument("--partial-rotary-factor", type=float, default=1.0,
                        help="Fraction of each query/key head rotated by RoPE (0, 1].")
    parser.add_argument("--position-base", type=float, default=10000.0,
                        help="Frequency base for rotary or absolute positions.")
    zap = parser.add_argument_group("Zapformer")
    zap.add_argument("--base-dim", type=int, default=64)
    zap.add_argument("--embed-multiple", type=int, default=6)
    zap.add_argument("--encoder-multiple", default="5,8,12,8",
                     help="Stack widths in base dimensions, overridden by --encoder-dim.")
    zap.add_argument("--feedforward-multiple", default="4,4,3,4")
    zap.add_argument("--conv-params", default="31,31,0,31")
    zap.add_argument("--aux-loss-scale", type=float, default=0.05)
    zipformer = parser.add_argument_group("Zipformer")
    parser.add_argument(
        "--num-encoder-layers",
        type=str,
        default=None,
        help="Number of encoder layers per stack, comma separated.",
    )

    parser.add_argument(
        "--downsampling-factor",
        type=str,
        default=None,
        help="Downsampling factor for each stack of encoder layers.",
    )

    zipformer.add_argument(
        "--feedforward-dim",
        type=str,
        default="512,768,1024,1536,1024,768",
        help="Zipformer feedforward dimension of the encoder layers, per stack, comma separated.",
    )

    parser.add_argument(
        "--num-heads",
        type=str,
        default=None,
        help="Number of attention heads in the encoder layers: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--encoder-dim",
        type=str,
        default=None,
        help="Embedding dimension in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--query-head-dim",
        type=str,
        default=None,
        help="Query/key dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--value-head-dim",
        type=str,
        default=None,
        help="Value dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--pos-head-dim",
        type=str,
        default="4",
        help="Positional-encoding dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    zipformer.add_argument(
        "--pos-dim",
        type=int,
        default="48",
        help="Positional-encoding embedding dimension",
    )

    zipformer.add_argument(
        "--encoder-unmasked-dim",
        type=str,
        default="192,192,256,256,256,192",
        help="Unmasked dimensions in the encoders, relates to augmentation during training.  "
        "A single int or comma-separated list.  Must be <= each corresponding encoder_dim.",
    )

    zipformer.add_argument(
        "--cnn-module-kernel",
        type=str,
        default="31,31,15,15,15,31",
        help="Sizes of convolutional kernels in convolution modules in each encoder stack: "
        "a single int or comma-separated list.",
    )


def _ints(value):
    return tuple(map(int, str(value).split(",")))


def resolve_encoder_defaults(params):
    # Older Zipformer checkpoint configs predate encoder_type.
    params.setdefault("encoder_type", "zipformer")
    if params.encoder_type not in _DEFAULTS:
        raise ValueError(f"Unsupported encoder type {params.encoder_type!r}")
    for name, value in _DEFAULTS[params.encoder_type].items():
        if params.get(name) is None:
            params[name] = value
    if params.encoder_type == "zapformer" and params.get("encoder_dim") is None:
        params.encoder_dim = ",".join(
            str(params.base_dim * n) for n in _ints(params.encoder_multiple)
        )
