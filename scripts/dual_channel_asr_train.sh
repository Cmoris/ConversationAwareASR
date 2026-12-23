#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python dual_channel_asr_train.py \
  --world-size 1 \
  --num-epochs 60 \
  --start-epoch 1 \
  --use-fp16 false \
  --exp-dir zipformer_smooth/exp_floor \
  --max-duration 200 \
  --drop-last false \
  --causal true \
  --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank \
  --lang dataprocessing/bpe \
  --lang-type bpe \
  --encoder-type zipformer \
  --use-raw-wav false \
  --positional-embedding relative \
  --num-encoder-layers 2,2,4,5,4,2 \
  --encoder-dim 192,256,512,768,512,256 \
  --feedforward-dim 512,768,1536,2048,1536,768 \
  --encoder-unmasked-dim 192,192,256,320,256,192 \
  --use-local-context true \
  --use-long-context true \
  --interaction-layers 4 \
  --interaction-heads 4 \
  --interaction-left-context 200 \
  --long-context-pool 5 \
  --long-context-blocks 150 \
  --window-duration 20 \
  --window-hop 10 \
  --window-snap 2 \
  --vad-loss-scale 0.2 \
  --vap-loss-scale 0.3
