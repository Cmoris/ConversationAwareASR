"""Dual-channel waveform frontend for the shared ASR and turn model."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_model import DualAsrModelFbank
from .encoder_interface import EncoderInterface
from .wav_model import ConvFeatureExtractionModel, GradMultiply


class DualAsrModelWav(DualAsrModelFbank):
    """Input [B, 2, samples] in target/partner order with one length per pair.

    Both lanes share convolution weights. The projection consumes their ordered
    concatenation, preserving the target identity for both task heads.
    """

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
        use_dialogue_state_classifier: bool = True,
        num_dialogue_states: int = 6,
        num_audio_selectors: int = 2,
        selector_num_heads: int = 4,
        selector_dropout: float = 0.1,
        use_selected_encoder_for_asr: bool = True,
        feature_grad_mult: float = 0.1,
        feature_enc_layers: Optional[List[Tuple[int, int, int]]] = None,
    ):
        super().__init__(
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
            use_dialogue_state_classifier=use_dialogue_state_classifier,
            num_dialogue_states=num_dialogue_states,
            num_audio_selectors=num_audio_selectors,
            selector_num_heads=selector_num_heads,
            selector_dropout=selector_dropout,
            use_selected_encoder_for_asr=use_selected_encoder_for_asr,
        )
        if feature_enc_layers is None:
            feature_enc_layers = [(feature_dim, 10, 5)] + [(feature_dim, 3, 2)] * 4
            feature_enc_layers += [(feature_dim, 2, 2)] * 2
        if not feature_enc_layers or feature_enc_layers[-1][0] != feature_dim:
            raise ValueError("feature_dim must match the final waveform convolution width")
        self.feature_enc_layers = feature_enc_layers
        self.feature_grad_mult = feature_grad_mult
        self.feature_extractor = ConvFeatureExtractionModel(conv_layers=feature_enc_layers)
        self.layer_norm = nn.LayerNorm(feature_dim)
        # Also support callers that supply a single-lane projection or a Conv2d frontend.
        input_dim = getattr(encoder_embed, "in_channels", 2 * feature_dim)
        self.channel_projection = (
            nn.Identity() if input_dim == 2 * feature_dim
            else nn.Linear(2 * feature_dim, input_dim)
        )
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

    def _prepare_encoder_input(self, x, x_lens):
        features, lengths = self.forward_features(x, x_lens)
        features = self.layer_norm(features.transpose(2, 3))
        features = features.transpose(1, 2).flatten(2)
        features = self.channel_projection(features)
        # The encoder builds its padding mask from the longest valid sequence.
        features = features[:, :lengths.max()]
        padding = torch.arange(features.size(1), device=x.device) >= lengths[:, None]
        return features.masked_fill(padding.unsqueeze(-1), 0.0), lengths
