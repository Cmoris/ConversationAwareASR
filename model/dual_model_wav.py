"""Dual-channel waveform frontend for the shared ASR and turn model."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_model import DualAsrModelFbank
from .encoder_interface import EncoderInterface
from .wav_model import ConvFeatureExtractionModel, GradMultiply


class DualAsrModelWav(DualAsrModelFbank):
    """Shared waveform front end for [B, 2, samples] with one length per pair."""

    def __init__(
        self,
        encoder_embed: nn.Module,
        encoder: EncoderInterface,
        decoder: Optional[nn.Module] = None,
        joiner: Optional[nn.Module] = None,
        attention_decoder: Optional[nn.Module] = None,
        feature_dim: int = 512,
        encoder_dim: int = 384,
        decoder_dim: int = 512,
        vocab_size: int = 500,
        use_transducer: bool = True,
        use_ctc: bool = False,
        use_attention_decoder: bool = False,
        interaction_heads: int = 4,
        interaction_dropout: float = 0.1,
        feature_grad_mult: float = 0.1,
        feature_enc_layers: Optional[List[Tuple[int, int, int]]] = None,
        interaction_layers: int = 4,
        history_frames: int = 100,
        long_history_steps: int = 150,
    ):
        super().__init__(
            interaction_layers=interaction_layers,
            history_frames=history_frames,
            long_history_steps=long_history_steps,
            encoder_embed=encoder_embed,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            attention_decoder=attention_decoder,
            encoder_dim=encoder_dim,
            decoder_dim=decoder_dim,
            vocab_size=vocab_size,
            use_transducer=use_transducer,
            use_ctc=use_ctc,
            use_attention_decoder=use_attention_decoder,
            interaction_heads=interaction_heads,
            interaction_dropout=interaction_dropout,
        )
        if feature_enc_layers is None:
            feature_enc_layers = [(feature_dim, 10, 5)] + [(feature_dim, 3, 2)] * 4
            feature_enc_layers += [(feature_dim, 2, 2)] * 2
        if not feature_enc_layers or feature_enc_layers[-1][0] != feature_dim:
            raise ValueError("feature_dim must match the final waveform convolution width")
        self.feature_enc_layers = feature_enc_layers
        self.feature_grad_mult = feature_grad_mult
        # Per-frame normalization avoids leaking later samples into earlier frames.
        self.feature_extractor = ConvFeatureExtractionModel(
            conv_layers=feature_enc_layers, mode="layer_norm"
        )
        self.layer_norm = nn.LayerNorm(feature_dim)
        # The existing waveform encoder projection expects two feature widths.
        self.input_width = getattr(encoder_embed, "in_channels", feature_dim)
        if self.input_width < feature_dim:
            raise ValueError("Waveform feature width exceeds the encoder input width")
        # Invert each unpadded convolution to retain short backchannels.
        self.min_samples = 9 if hasattr(encoder_embed, "conv") else 1
        for _, kernel, stride in reversed(feature_enc_layers):
            self.min_samples = (self.min_samples - 1) * stride + kernel

    def forward_features(
        self, source: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract [B, 2, C, frames] and convert paired sample counts to frames."""
        if source.ndim != 3 or source.size(1) != 2:
            raise ValueError(f"Expected [B, 2, samples], got {source.shape}")
        batch, _, samples = source.shape
        if x_lens.shape != (batch,) or (x_lens <= 0).any() or (x_lens > samples).any():
            raise ValueError("Expected one positive sample count per pair within the input width")
        lengths = x_lens.to(device=source.device, dtype=torch.long)
        padding = torch.arange(samples, device=source.device) >= lengths[:, None]
        source = source.masked_fill(padding[:, None, :], 0.0)
        if samples < self.min_samples:
            source = F.pad(source, (0, self.min_samples - samples))
        lengths = lengths.clamp_min(self.min_samples).repeat_interleave(2)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.feature_grad_mult > 0):
            features, lengths = self.feature_extractor(source.flatten(0, 1), lengths)
            if self.feature_grad_mult > 0 and self.feature_grad_mult != 1.0:
                features = GradMultiply.apply(features, self.feature_grad_mult)
        return features.unflatten(0, (batch, 2)), lengths[::2]

    def _prepare_lanes(self, x, x_lens):
        # The first convolutional output ends at 20 ms, the second at 40 ms.
        left = self.min_samples - 320
        x = F.pad(x, (left, 0))
        x_lens = x_lens + left
        features, lengths = self.forward_features(x, x_lens)
        features = self.layer_norm(features.flatten(0, 1).transpose(1, 2))
        features = features[:, :lengths.max()]
        if features.size(-1) != self.input_width:
            features = F.pad(features, (0, self.input_width - features.size(-1)))
        lengths = lengths.repeat_interleave(2)
        padding = torch.arange(features.size(1), device=x.device) >= lengths[:, None]
        return features.masked_fill(padding.unsqueeze(-1), 0.0), lengths
