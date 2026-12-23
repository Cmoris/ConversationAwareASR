#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

DATA_DIR=${DATA_DIR:-/ctd/Works/m-wu/Datasets/DuplexConv}
CUTS_DIR=dataprocessing/duplexconv_cuts
LANG_DIR=dataprocessing/shared_bpe
SMOOTHCONV_CUTS_DIR=dataprocessing/smoothconv_cuts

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

# Shared BPE over DuplexConv and SmoothConv; drop the second dir for DuplexConv only.
python -m dataprocessing.bpe_training_text \
  --fbank-dir "$CUTS_DIR/fbank" "$SMOOTHCONV_CUTS_DIR/fbank" \
  --output "$LANG_DIR/train_text.txt"

# Lane tags are listed explicitly so they exist even when absent from the text
# (e.g. <wait>); --markup-as-symbols adds the remaining <...> tags.
python -m dataprocessing.train_bpe_model \
  --lang-dir "$LANG_DIR" \
  --transcript "$LANG_DIR/train_text.txt" \
  --model-type bpe \
  --vocab-size 6000 \
  --allow-smaller-vocab \
  --user-defined-symbol '<pause>' \
  --user-defined-symbol '<backchannel>' \
  --user-defined-symbol '<complete>' \
  --user-defined-symbol '<incomplete>' \
  --user-defined-symbol '<wait>' \
  --user-defined-symbol '<seg>' \
  --markup-as-symbols
