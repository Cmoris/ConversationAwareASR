# Dual-channel acoustic encoders

Each encoder lives with its own frontend in `zipformer/` or `zapformer/`.
Import Zipformer components with
`from model.encoders.zipformer import Zipformer2, Conv2dSubsampling`.
The shared scaling layers and encoder interface remain in `model/`.

From the repository root in the icefall environment, select the encoder with
`--encoder-type`. The default is Zipformer. Both variants encode each channel
of the paired Fbanks separately with shared weights and share the same
speaker selector, ASR and turn heads.

```powershell
python dual_channel_asr_train.py --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank --lang dataprocessing/bpe --lang-type bpe --encoder-type zipformer --base-lr 3e-4 --exp-dir exp_smoothconv_dual
python dual_channel_asr_train.py --smoothconv-fbank-dir dataprocessing/smoothconv_cuts/fbank --lang dataprocessing/bpe --lang-type bpe --encoder-type zapformer --base-lr 3e-4 --exp-dir exp_smoothconv_dual_zapformer
```

| Default | Zipformer | Zapformer |
| --- | --- | --- |
| Layers per stack | 2,2,3,4,3,2 | 6,8,20,8 |
| Stack widths | 192,256,384,512,384,256 | 320,512,768,512 |
| Task input width | 512 | 768 |
| Full model with 5000 tokens and four turn labels | 80.5M | 243.7M |

Zapformer requires more memory. Reduce `--max-duration` to lower the batch
size, or try `--num-encoder-layers 1` for a shallow run. A single layer count
applies to every stack. Resume each run with its original encoder and settings.

## Positional embeddings

Choose one mode for either encoder and either input frontend. The shell launcher sets `--exp-dir zipformer/exp` explicitly. Override
`--exp-dir` for each experiment to keep checkpoints separate.

| Flag | Computation |
| --- | --- |
| `--positional-embedding relative` | Original encoder-specific relative scores (default) |
| `--positional-embedding rope` | Rotate Q/K before the attention dot product in every layer |
| `--positional-embedding absolute` | Add sinusoidal positions once after the frontend |

RoPE and absolute use `model/position_embedding.py` and disable the native
relative score branch. Both accept `--position-base` (default 10000).
For RoPE, `--partial-rotary-factor 0.5` rotates half of each query/key head,
rounded down to an even width. The default is 1.0. Use distinct experiment
directories when comparing factors or bases. Resume with the original settings.

When calling the encoder's `streaming_forward` directly in absolute mode, pass
`position_offset` as the cumulative number of input frames after the frontend.
RoPE uses the cached left context to align positions automatically.

## Waveform input

Add `--use-raw-wav true` to train on the original stereo audio. The same
channel manifests provide segment boundaries, channel IDs and labels.
The waveform loader skips Fbank values and SpecAugment. Source recordings
must be accessible at the manifest paths and match `--sample-rate` (16000).
The shared convolution stack produces 512 values per channel every 320
samples. A linear layer projects the ordered 1024-dimensional pair to the
encoder input width. Use separate checkpoints for the two input modes.
When calling Python without `--exp-dir`, waveform runs include `_wav` in the directory name.

The local Zapformer sources come from icefall/egs/librispeech/ASR/zapformer
under Apache 2.0. Local changes use package imports, eager activation functions,
current AMP decorators and padding for single-stack configurations. The dual
trainer keeps AdamW and Eden for both models. Zapformer auxiliary gradients
use `--aux-loss-scale` (default 0.05, reduced fourfold after 2000 steps).
Set it to zero to disable them.

To add an encoder, register its defaults in config.py and return EncoderParts
from factory.py. The frontend consumes [B,T,160] and returns [B,S,C] and lengths.
The encoder takes [S,B,C], lengths and a [B,S] padding mask. It returns
[U,B,D] and lengths. Both current paths subsample by approximately four overall
and require nine input frames. The task heads use D from EncoderParts.

Run `python -m model.encoders.test_dual_encoders` for synthetic CPU tests.
