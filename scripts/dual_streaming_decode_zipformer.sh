#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# 修改实验目录或权重文件名。指定 --epoch 时从该目录读取对应轮次。
exp_dir="zipformer_smooth/exp_v3_strict"

"${PYTHON:-python}" dual_streaming_decode.py \
  --exp-dir "$exp_dir" \
  --default-checkpoint best-valid-loss.pt \
  --split test \
  --continuous \
  --stream-mode auto \
  --decoding-method greedy_search \
  --chunk-size 2 \
  --left-context-frames 256 \
  --final-only \
  --print-transcripts \
  "$@"
