#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python dual_channel_asr_train.py \
  --world-size 1 \
  --num-epochs 30 \
  --start-epoch 1 \
  --use-fp16 true \
  --base-lr 1e-4 \
  --exp-dir zipformer/exp_floor_v2 \
  --session-dir dataprocessing/floor_v2 \
  --lang dataprocessing/bpe_v2 \
  --lang-type bpe \
  --encoder-type zipformer \
  --use-raw-wav false \
  --positional-embedding relative \
  --causal true \
  --chunk-size 2 \
  --left-context-frames 300 \
  --use-ctc true \
  --use-transducer false \
  --floor-scheme C \
  --interaction-layers 4 \
  --history-frames 100 \
  --long-history-steps 150 \
  --boundary-loss-scale 0.2 \
  --vad-loss-scale 0.2 \
  --vap-loss-scale 0.3 \
  "$@"
