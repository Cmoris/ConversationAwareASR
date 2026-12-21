#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="0"

python dual_streaming_decode.py \
  --exp-dir zipformer_duplex/exp_selector \
  --checkpoint zipformer_duplex/exp_selector/best-valid-loss.pt \
  --use-averaged-model false \
  --smoothconv-fbank-dir dataprocessing/duplexconv_cuts/fbank \
  --split test \
  --max-duration 60 \
  --decoding-method greedy_search \
  --beam 4 \
  --chunk-size 32 \
  --left-context-frames 256 \
  --stream-mode auto \
  --output-dir zipformer_duplex/exp_selector/streaming_decode
