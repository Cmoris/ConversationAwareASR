#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="0,1,2,3"

# For non-streaming model training:
python dual_channel_asr_train.py \
  --world-size 4 \
  --num-epochs 30 \
  --start-epoch 1 \
  --use-fp16 1 \
  --exp-dir zipformer/exp \
  --max-duration 1000 \
  --causal false \
  --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank \
  --lang dataprocessing/bpe \
  --lang-type bpe \
  --encoder-type zipformer \
  --use-raw-wav false \
  --positional-embedding relative \
  --base-lr 3e-4 \
  "$@"
