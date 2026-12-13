#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/single_channel.bash

exec "${PYTHON:-python}" decode.py \
  "${single_args[@]}" \
  --epoch 100 \
  --avg 20 \
  --use-averaged-model true \
  --chunk-size 32 \
  --left-context-frames 256 \
  --max-duration 100 \
  --decoding-method greedy_search \
  "$@"
