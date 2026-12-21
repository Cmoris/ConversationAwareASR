#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

DATA_DIR=${DATA_DIR:-/ctd/Works/m-wu/Datasets/DuplexConv}
CUTS_DIR=${CUTS_DIR:-dataprocessing/duplexconv_cuts}
LANG_DIR=${LANG_DIR:-dataprocessing/shared_bpe}
BPE_VOCAB_SIZE=${BPE_VOCAB_SIZE:-5000}

python -m dataprocessing.preparedata \
  --dataset-format duplexconv \
  --data-dir "$DATA_DIR" \
  --output-dir "$CUTS_DIR" \
  --cut-mode multichannel \
  --sampling-rate 16000 \
  --text-mode raw \
  --dev-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42

python -m dataprocessing.compute_fbank \
  --manifest-dir "$CUTS_DIR" \
  --splits train dev test

FBANK_DIRS=("$CUTS_DIR/fbank")
if [[ -n "${SMOOTHCONV_CUTS_DIR:-}" ]]; then
  FBANK_DIRS+=("$SMOOTHCONV_CUTS_DIR/fbank")
fi
python -m dataprocessing.bpe_training_text \
  --fbank-dir "${FBANK_DIRS[@]}" \
  --output "$LANG_DIR/train_text.txt"

python -m dataprocessing.train_bpe_model \
  --lang-dir "$LANG_DIR" \
  --transcript "$LANG_DIR/train_text.txt" \
  --model-type bpe \
  --vocab-size "$BPE_VOCAB_SIZE" \
  --allow-smaller-vocab \
  --markup-as-symbols
