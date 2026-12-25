#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Zipformer2 M. One layer count per stack, in downsampling order.
# Example: bash scripts/dual_channel_asr_train_zipformer.sh --num-encoder-layers 2,2,4,5,4,2
num_encoder_layers="${NUM_ENCODER_LAYERS:-2,2,3,4,3,2}"

python dual_channel_asr_train.py \
  --world-size 1 \
  --num-epochs 60 \
  --start-epoch 1 \
  --use-fp16 false \
  --exp-dir zipformer_smooth/exp_v3_strict \
  --max-duration 200 \
  --drop-last false \
  --causal true \
  --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank \
  --lang dataprocessing/bpe \
  --lang-type bpe \
  --encoder-type zipformer \
  --use-raw-wav false \
  --strict-streaming true \
  --chunk-size 2 \
  --left-context-frames 256 \
  --use-transducer true \
  --use-ctc false \
  --positional-embedding relative \
  --num-encoder-layers "$num_encoder_layers" \
  --downsampling-factor 1,2,2,2,2,2 \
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
  --vap-loss-scale 0.3 \
  --floor-loss-scale 0.2 \
  "$@"
