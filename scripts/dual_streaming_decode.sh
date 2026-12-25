#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Default encoder: Zapformer.
exec bash scripts/dual_streaming_decode_zapformer.sh "$@"
