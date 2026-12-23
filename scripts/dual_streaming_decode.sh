#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="0"

python dual_streaming_decode.py \
  --exp-dir zapformer_smooth/exp_floor \
  --checkpoint zapformer_smooth/exp_floor/best-valid-loss.pt \
  --use-averaged-model false \
  --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank \
  --split test \
  --max-duration 60 \
  --decoding-method greedy_search \
  --chunk-size 2 \
  --left-context-frames 256 \
  --stream-mode auto \
  --output-dir zapformer_smooth/exp_floor/streaming_decode
