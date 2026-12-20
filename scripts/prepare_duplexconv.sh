#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  printf 'Usage: bash %s DUPLEXCONV_DIR [VOCAB_SIZE]\n' "${0##*/}" >&2
  exit 2
fi

data_dir="$(cd -- "$1" && pwd -P)"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python -m dataprocessing.preparedata \
  --data-dir "$data_dir" \
  --output-dir dataprocessing/duplexconv_floor_v2 \
  --cut-mode session \
  --duplex-layout \
  --sampling-rate 16000 \
  --dev-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42 \
  --delay-ms 0

python -m dataprocessing.train_bpe_model \
  --lang-dir dataprocessing/duplexconv_bpe_v2 \
  --transcript dataprocessing/duplexconv_floor_v2/session_train.txt \
  --model-type bpe \
  --vocab-size "${2:-5000}" \
  --floor-symbols
