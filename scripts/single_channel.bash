# Shared settings for the single-channel ReazonSpeech Fbank checkpoints.
single_args=(
  --lang dataprocessing/bpe
  --lang-type bpe
  --bpe-model dataprocessing/bpe/bpe.model
  --manifest-dir dataprocessing/cuts
  --exp-dir exp_feature_adamw
  --use-pretrained false
  --use-raw-wav false
  --encoder-embed-type conv
  --causal true
  --encoder-dim 192,256,448,768,448,192
)
