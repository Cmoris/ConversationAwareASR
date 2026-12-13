#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/single_channel.bash

exec "${PYTHON:-python}" streaming_decode.py \
  "${single_args[@]}" \
  --epoch 100 \
  --avg 1 \
  --use-averaged-model false \
  --chunk-size 32 \
  --left-context-frames 256 \
  --decoding-method greedy_search \
  "$@"
