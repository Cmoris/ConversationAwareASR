#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

DATA_DIR=${DATA_DIR:-/ctd/Works/m-wu/Datasets/SmoothConv}
CUTS_DIR=dataprocessing_main/smoothconv_cuts
LANG_DIR=dataprocessing_main/bpe

python -m dataprocessing_main.preparedata \
  --data-dir "$DATA_DIR" \
  --output-dir "$CUTS_DIR" \
  --cut-mode multichannel \
  --sampling-rate 16000 \
  --assume-annotated-gaps-silent \
  --text-mode raw \
  --dev-ratio 0.1 \
  --test-ratio 0.1 \
  --seed 42

python -m dataprocessing_main.compute_fbank \
  --manifest-dir "$CUTS_DIR" \
  --splits train dev test

python -m dataprocessing_main.bpe_training_text \
  --fbank-dir "$CUTS_DIR/fbank" \
  --output "$LANG_DIR/train_text.txt"

python -m dataprocessing_main.train_bpe_model \
  --lang-dir "$LANG_DIR" \
  --transcript "$LANG_DIR/train_text.txt" \
  --model-type bpe \
  --vocab-size 5000 \
  --user-defined-symbol '<pause>' \
  --user-defined-symbol '<backchannel>' \
  --user-defined-symbol '<complete>' \
  --user-defined-symbol '<incomplete>' \
  --user-defined-symbol '<wait>' \
  --user-defined-symbol '<seg>'
