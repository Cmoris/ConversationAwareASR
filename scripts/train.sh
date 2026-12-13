#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/single_channel.bash

exec "${PYTHON:-python}" asr_train.py \
  "${single_args[@]}" \
  --num-epochs 100 \
  --base-lr 1e-4 \
  --tensorboard false \
  --max-duration 500 \
  --enable-spec-aug false \
  "$@"
