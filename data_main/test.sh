python -m data_main.test_dual_channel_datamodule \
  --smoothconv-fbank-dir dataprocessing_main/smoothconv_cuts/fbank \
  --split dev \
  --num-batches 2 \
  --max-samples 4 \
  --max-duration 30 \
  --num-workers 0 \
  --return-cuts true \
  --with-activity true
