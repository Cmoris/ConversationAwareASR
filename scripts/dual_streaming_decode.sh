#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# With no arguments, decode the checkpoint produced by the default training script.
if (( $# == 0 )); then
  set -- --checkpoint zapformer_smooth/exp_floor/best-valid-loss.pt --final-only
fi

exec "${PYTHON:-python}" dual_streaming_decode.py --print-transcripts "$@"
