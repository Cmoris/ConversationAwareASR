#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="0,1"

# For non-streaming model training:
python dual_channel_asr_train.py \
  --world-size 2 \
  --num-epochs 60 \
  --start-epoch 1 \
  --use-fp16 false \
  --exp-dir zipformer_smooth/exp_floor \
  --max-duration 200 \
  --causal true \
  --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank \
  --lang dataprocessing/bpe \
  --lang-type bpe \
  --encoder-type zipformer \
  --use-raw-wav false \
  --positional-embedding relative \
  --use-local-context true \
  --use-long-context true \
  --interaction-layers 4 \
  --interaction-heads 4 \
  --interaction-left-context 200 \
  --long-context-pool 5 \
  --long-context-blocks 150 \
  --boundary-loss-scale 0.2 \
  --vad-loss-scale 0.2 \
  --vap-loss-scale 0.3 \
  "$@"
