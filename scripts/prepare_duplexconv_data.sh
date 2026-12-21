#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

DATA_DIR=/ctd/Works/m-wu/Datasets/DuplexConv
CUTS_DIR=dataprocessing/duplexconv_cuts
SMOOTHCONV_CUTS_DIR=dataprocessing/smoothconv_cuts
# Shared by DuplexConv pre-training and SmoothConv fine-tuning.
LANG_DIR=dataprocessing/shared_bpe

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

python -m dataprocessing.bpe_training_text \
  --fbank-dir "$CUTS_DIR/fbank" "$SMOOTHCONV_CUTS_DIR/fbank" \
  --output "$LANG_DIR/train_text.txt"

python -m dataprocessing.train_bpe_model \
  --lang-dir "$LANG_DIR" \
  --transcript "$LANG_DIR/train_text.txt" \
  --model-type bpe \
  --vocab-size 5000 \
  --markup-as-symbols
