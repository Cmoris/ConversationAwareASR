from typing import Optional, Tuple

import k2
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder_interface import EncoderInterface
from lhotse.dataset import SpecAugment
from .scaling import ScaledLinear

from utils.utils import add_sos, make_pad_mask, time_warp, torch_autocast


class AudioEmbeddingSelector(nn.Module):
    """Frame-wise soft selector over several audio embedding experts.

    Input/Output:
      x: (B, T, C)
      selected: (B, T, C)
      expert_out: (B, T, K, C), where K = num_selectors
    """

    def __init__(
        self,
        encoder_dim: int,
        num_selectors: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_selectors = num_selectors
        self.selector = nn.Linear(encoder_dim, num_selectors)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(encoder_dim),
                    nn.Linear(encoder_dim, encoder_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(encoder_dim, encoder_dim),
                )
                for _ in range(num_selectors)
            ]
        )
        self.out_norm = nn.LayerNorm(encoder_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        selector_logits = self.selector(x)  # (B, T, K)
        selector_weights = torch.softmax(selector_logits, dim=-1)  # (B, T, K)

        expert_out = torch.stack([expert(x) for expert in self.experts], dim=2)
        selected = (expert_out * selector_weights.unsqueeze(-1)).sum(dim=2)
        selected = self.out_norm(x + selected)

        if padding_mask is not None:
            selected = selected.masked_fill(padding_mask.unsqueeze(-1), 0.0)
            expert_out = expert_out.masked_fill(padding_mask[:, :, None, None], 0.0)

        return selected, selector_logits, selector_weights, expert_out


class TwoLanguageCrossAttention(nn.Module):
    """Cross attention between two selected audio-embedding streams.

    This module assumes num_selectors >= 2 and uses the first two expert streams
    as two language/speaker/state views. If you only need hard 2-way selection,
    set num_audio_selectors=2.
    """
    def __init__(
        self,
        encoder_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lang0_to_lang1 = nn.MultiheadAttention(
            encoder_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.lang1_to_lang0 = nn.MultiheadAttention(
            encoder_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.fuse = nn.Sequential(
            nn.Linear(encoder_dim * 2, encoder_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, encoder_dim),
        )
        self.norm = nn.LayerNorm(encoder_dim)

    def forward(
        self,
        embedding: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert embedding.size(2) >= 2, embedding.shape
        lang0 = embedding[:, :, 0, :]  # (B, T, C)
        lang1 = embedding[:, :, 1, :]  # (B, T, C)

        lang0_ctx, _ = self.lang0_to_lang1(
            query=lang0,
            key=lang1,
            value=lang1,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        lang1_ctx, _ = self.lang1_to_lang0(
            query=lang1,
            key=lang0,
            value=lang0,
            key_padding_mask=padding_mask,
            need_weights=False,
        )

        fused = self.fuse(torch.cat([lang0_ctx, lang1_ctx], dim=-1))
        fused = self.norm((lang0 + lang1) * 0.5 + fused)

        if padding_mask is not None:
            fused = fused.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return fused


class DialogueStateClassifier(nn.Module):
    """Chunk/utterance-level dialogue state classifier from encoder outputs."""

    def __init__(
        self,
        encoder_dim: int,
        num_states: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, encoder_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim, num_states),
        )

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
    ) -> torch.Tensor:
        # masked mean pooling: (B, T, C) -> (B, C)
        padding_mask = make_pad_mask(encoder_out_lens).to(encoder_out.device)
        valid_mask = (~padding_mask).unsqueeze(-1).to(encoder_out.dtype)
        pooled = (encoder_out * valid_mask).sum(dim=1)
        pooled = pooled / encoder_out_lens.clamp(min=1).unsqueeze(-1).to(encoder_out.dtype)
        return self.classifier(pooled)


class DualAsrModelFbank(nn.Module):
    def __init__(
        self,
        encoder_embed: nn.Module,
        encoder: EncoderInterface,
        decoder: Optional[nn.Module] = None,
        joiner: Optional[nn.Module] = None,
        attention_decoder: Optional[nn.Module] = None,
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
    ):
        """A joint CTC & Transducer ASR model.

        - Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks (http://imagine.enpc.fr/~obozinsg/teaching/mva_gm/papers/ctc.pdf)
        - Sequence Transduction with Recurrent Neural Networks (https://arxiv.org/pdf/1211.3711.pdf)
        - Pruned RNN-T for fast, memory-efficient ASR training (https://arxiv.org/pdf/2206.13236.pdf)

        Args:
          encoder_embed:
            It is a Convolutional 2D subsampling module. It converts
            an input of shape (N, T, idim) to an output of of shape
            (N, T', odim), where T' = (T-3)//2-2 = (T-7)//2.
          encoder:
            It is the transcription network in the paper. Its accepts
            two inputs: `x` of (N, T, encoder_dim) and `x_lens` of shape (N,).
            It returns two tensors: `logits` of shape (N, T, encoder_dim) and
            `logit_lens` of shape (N,).
          decoder:
            It is the prediction network in the paper. Its input shape
            is (N, U) and its output shape is (N, U, decoder_dim).
            It should contain one attribute: `blank_id`.
            It is used when use_transducer is True.
          joiner:
            It has two inputs with shapes: (N, T, encoder_dim) and (N, U, decoder_dim).
            Its output shape is (N, T, U, vocab_size). Note that its output contains
            unnormalized probs, i.e., not processed by log-softmax.
            It is used when use_transducer is True.
          use_transducer:
            Whether use transducer head. Default: True.
          use_ctc:
            Whether use CTC head. Default: False.
          use_attention_decoder:
            Whether use attention-decoder head. Default: False.
        """
        super().__init__()

        assert (
            use_transducer or use_ctc
        ), f"At least one of them should be True, but got use_transducer={use_transducer}, use_ctc={use_ctc}"

        assert isinstance(encoder, EncoderInterface), type(encoder)

        self.encoder_embed = encoder_embed
        self.encoder = encoder

        self.use_transducer = use_transducer
        if use_transducer:
            # Modules for Transducer head
            assert decoder is not None
            assert hasattr(decoder, "blank_id")
            assert joiner is not None

            self.decoder = decoder
            self.joiner = joiner

            self.simple_am_proj = ScaledLinear(
                encoder_dim, vocab_size, initial_scale=0.25
            )
            self.simple_lm_proj = ScaledLinear(
                decoder_dim, vocab_size, initial_scale=0.25
            )
        else:
            assert decoder is None
            assert joiner is None

        self.use_ctc = use_ctc
        if use_ctc:
            # Modules for CTC head
            self.ctc_output = nn.Sequential(
                nn.Dropout(p=0.1),
                nn.Linear(encoder_dim, vocab_size),
                nn.LogSoftmax(dim=-1),
            )

        self.use_attention_decoder = use_attention_decoder
        if use_attention_decoder:
            self.attention_decoder = attention_decoder
        else:
            assert attention_decoder is None

        # Optional dialogue-state branch.  This branch first selects/fuses
        # audio embeddings and then predicts a chunk-level dialogue state.
        # If use_selected_encoder_for_asr=True, the fused embedding is also
        # fed to Transducer/CTC/AED heads.
        self.use_dialogue_state_classifier = use_dialogue_state_classifier
        self.use_selected_encoder_for_asr = use_selected_encoder_for_asr
        if use_dialogue_state_classifier:
            assert num_audio_selectors >= 2, num_audio_selectors
            self.audio_embedding_selector = AudioEmbeddingSelector(
                encoder_dim=encoder_dim,
                num_selectors=num_audio_selectors,
                dropout=selector_dropout,
            )
            self.language_cross_attention = TwoLanguageCrossAttention(
                encoder_dim=encoder_dim,
                num_heads=selector_num_heads,
                dropout=selector_dropout,
            )
            self.dialogue_fusion = nn.Sequential(
                nn.LayerNorm(encoder_dim * 3),
                nn.Linear(encoder_dim * 3, encoder_dim),
                nn.SiLU(),
                nn.Dropout(selector_dropout),
                nn.Linear(encoder_dim, encoder_dim),
            )
            self.dialogue_fusion_norm = nn.LayerNorm(encoder_dim)
            self.dialogue_state_classifier = DialogueStateClassifier(
                encoder_dim=encoder_dim,
                num_states=num_dialogue_states,
                dropout=selector_dropout,
            )

    def _prepare_encoder_input(self, x, x_lens):
        if x.ndim == 4:
            if x.size(1) != 2:
                raise ValueError(f"Expected target and partner Fbanks, got {x.shape}")
            x = x.transpose(1, 2).flatten(2)
        # Conv2dSubsampling needs nine frames to produce one encoder frame.
        # Preserve short turn examples by extending both lanes with silence.
        min_frames = 9
        if x.size(1) < min_frames:
            x = F.pad(x, (0, 0, 0, min_frames - x.size(1)), value=-23.02585)
        return x, x_lens.clamp_min(min_frames)

    def forward_encoder(
        self, x: torch.Tensor, x_lens: torch.Tensor, encoder_aux_loss_scale: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute encoder outputs.
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.

        Returns:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
        """
        # logging.info(f"Memory allocated at entry: {torch.cuda.memory_allocated() // 1000000}M")
        x, x_lens = self.encoder_embed(x, x_lens)
        # logging.info(f"Memory allocated after encoder_embed: {torch.cuda.memory_allocated() // 1000000}M")

        src_key_padding_mask = make_pad_mask(x_lens)
        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)

        kwargs = {"aux_loss_scale": encoder_aux_loss_scale} if encoder_aux_loss_scale else {}
        encoder_out, encoder_out_lens = self.encoder(x, x_lens, src_key_padding_mask, **kwargs)

        encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
        assert torch.all(encoder_out_lens > 0), (x_lens, encoder_out_lens)

        return encoder_out, encoder_out_lens

    def forward_ctc(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          targets:
            Target Tensor of shape (sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
        """
        # Compute CTC log-prob
        ctc_output = self.ctc_output(encoder_out)  # (N, T, C)

        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs=ctc_output.permute(1, 0, 2),  # (T, N, C)
            targets=targets.cpu(),
            input_lengths=encoder_out_lens.cpu(),
            target_lengths=target_lengths.cpu(),
            reduction="sum",
        )
        return ctc_loss

    def forward_cr_ctc(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute CTC loss with consistency regularization loss.
        Args:
          encoder_out:
            Encoder output, of shape (2 * N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (2 * N,).
          targets:
            Target Tensor of shape (2 * sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
        """
        # Compute CTC loss
        ctc_output = self.ctc_output(encoder_out)  # (2 * N, T, C)
        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs=ctc_output.permute(1, 0, 2),  # (T, 2 * N, C)
            targets=targets.cpu(),
            input_lengths=encoder_out_lens.cpu(),
            target_lengths=target_lengths.cpu(),
            reduction="sum",
        )

        # Compute consistency regularization loss
        batch_size = ctc_output.shape[0]
        assert batch_size % 2 == 0, batch_size
        # exchange: [x1, x2] -> [x2, x1]
        exchanged_targets = torch.roll(ctc_output.detach(), batch_size // 2, dims=0)
        cr_loss = nn.functional.kl_div(
            input=ctc_output,
            target=exchanged_targets,
            reduction="none",
            log_target=True,
        )  # (2 * N, T, C)
        length_mask = make_pad_mask(encoder_out_lens).unsqueeze(-1)
        cr_loss = cr_loss.masked_fill(length_mask, 0.0).sum()

        return ctc_loss, cr_loss

    def forward_transducer(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        y: k2.RaggedTensor,
        y_lens: torch.Tensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Transducer loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
        """
        # Now for the decoder, i.e., the prediction network
        blank_id = self.decoder.blank_id
        sos_y = add_sos(y, sos_id=blank_id)

        # sos_y_padded: [B, S + 1], start with SOS.
        sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id)

        # decoder_out: [B, S + 1, decoder_dim]
        decoder_out = self.decoder(sos_y_padded)

        # Note: y does not start with SOS
        # y_padded : [B, S]
        y_padded = y.pad(mode="constant", padding_value=0)

        y_padded = y_padded.to(torch.int64)
        boundary = torch.zeros(
            (encoder_out.size(0), 4),
            dtype=torch.int64,
            device=encoder_out.device,
        )
        boundary[:, 2] = y_lens
        boundary[:, 3] = encoder_out_lens

        lm = self.simple_lm_proj(decoder_out)
        am = self.simple_am_proj(encoder_out)

        # if self.training and random.random() < 0.25:
        #    lm = penalize_abs_values_gt(lm, 100.0, 1.0e-04)
        # if self.training and random.random() < 0.25:
        #    am = penalize_abs_values_gt(am, 30.0, 1.0e-04)

        with torch_autocast(enabled=False):
            simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
                lm=lm.float(),
                am=am.float(),
                symbols=y_padded,
                termination_symbol=blank_id,
                lm_only_scale=lm_scale,
                am_only_scale=am_scale,
                boundary=boundary,
                reduction="sum",
                return_grad=True,
            )

        # ranges : [B, T, prune_range]
        ranges = k2.get_rnnt_prune_ranges(
            px_grad=px_grad,
            py_grad=py_grad,
            boundary=boundary,
            s_range=prune_range,
        )

        # am_pruned : [B, T, prune_range, encoder_dim]
        # lm_pruned : [B, T, prune_range, decoder_dim]
        am_pruned, lm_pruned = k2.do_rnnt_pruning(
            am=self.joiner.encoder_proj(encoder_out),
            lm=self.joiner.decoder_proj(decoder_out),
            ranges=ranges,
        )

        # logits : [B, T, prune_range, vocab_size]

        # project_input=False since we applied the decoder's input projections
        # prior to do_rnnt_pruning (this is an optimization for speed).
        logits = self.joiner(am_pruned, lm_pruned, project_input=False)

        with torch_autocast(enabled=False):
            pruned_loss = k2.rnnt_loss_pruned(
                logits=logits.float(),
                symbols=y_padded,
                ranges=ranges,
                termination_symbol=blank_id,
                boundary=boundary,
                reduction="sum",
            )

        return simple_loss, pruned_loss

    def _encode_tasks(self, x, x_lens, encoder_aux_loss_scale=0.0):
        encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens, encoder_aux_loss_scale)

        return self.fuse_encoder_outputs(encoder_out, encoder_out_lens)

    def fuse_encoder_outputs(self, encoder_out, encoder_out_lens):
        """Apply the shared dialogue heads to full or accumulated encoder states."""
        dialogue_state_logits = None
        selector_logits = None
        selector_weights = None

        if self.use_dialogue_state_classifier:
            padding_mask = make_pad_mask(encoder_out_lens).to(encoder_out.device)

            selected_out, selector_logits, selector_weights, expert_out = (
                self.audio_embedding_selector(encoder_out, padding_mask=padding_mask)
            )
            cross_out = self.language_cross_attention(
                expert_out, padding_mask=padding_mask
            )

            fused_out = self.dialogue_fusion(
                torch.cat([encoder_out, selected_out, cross_out], dim=-1)
            )
            fused_out = self.dialogue_fusion_norm(encoder_out + fused_out)
            fused_out = fused_out.masked_fill(padding_mask.unsqueeze(-1), 0.0)

            dialogue_state_logits = self.dialogue_state_classifier(
                fused_out, encoder_out_lens
            )
            if self.use_selected_encoder_for_asr:
                encoder_out = fused_out

        return encoder_out, encoder_out_lens, dialogue_state_logits, selector_logits, selector_weights

    def encode_for_inference(self, x, x_lens):
        """Return ASR encoder states, their lengths and utterance turn logits."""
        x, x_lens = self._prepare_encoder_input(x, x_lens)
        encoder_out, lengths, turn_logits, _, _ = self._encode_tasks(x, x_lens)
        return encoder_out, lengths, turn_logits

    def forward(
        self,
        x: torch.Tensor,
        x_lens: torch.Tensor,
        y: k2.RaggedTensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        use_cr_ctc: bool = False,
        use_spec_aug: bool = False,
        spec_augment: Optional[SpecAugment] = None,
        supervision_segments: Optional[torch.Tensor] = None,
        time_warp_factor: Optional[int] = 80,
        dialogue_state_labels: Optional[torch.Tensor] = None,
        dialogue_state_loss_scale: float = 1.0,
        return_dialogue_state_outputs: bool = False,
        asr_valid: Optional[torch.Tensor] = None,
        encoder_aux_loss_scale: float = 0.0,
    ):
        x, x_lens = self._prepare_encoder_input(x, x_lens)
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert y.num_axes == 2, y.num_axes

        assert x.size(0) == x_lens.size(0) == y.dim0, (x.shape, x_lens.shape, y.dim0)

        device = x.device

        if use_cr_ctc:
            assert self.use_ctc
            if use_spec_aug:
                assert spec_augment is not None and spec_augment.time_warp_factor < 1
                # Apply time warping before input duplicating
                assert supervision_segments is not None
                x = time_warp(
                    x,
                    time_warp_factor=time_warp_factor,
                    supervision_segments=supervision_segments,
                )
                # Independently apply frequency masking and time masking to the two copies
                x = spec_augment(x.repeat(2, 1, 1))
            else:
                x = x.repeat(2, 1, 1)
            x_lens = x_lens.repeat(2)
            y = k2.ragged.cat([y, y], axis=0)
            if dialogue_state_labels is not None:
                dialogue_state_labels = dialogue_state_labels.repeat(2)
            if asr_valid is not None:
                asr_valid = asr_valid.repeat(2)

        encoder_out, encoder_out_lens, dialogue_state_logits, selector_logits, selector_weights = (
            self._encode_tasks(x, x_lens, encoder_aux_loss_scale)
        )
        encoder_frames = encoder_out_lens.sum()
        dialogue_state_loss = encoder_out.new_zeros(())
        if dialogue_state_logits is not None and dialogue_state_labels is not None:
            dialogue_state_loss = F.cross_entropy(
                dialogue_state_logits,
                dialogue_state_labels.to(device, dtype=torch.long),
                ignore_index=-100,
                reduction="sum",
            ) * dialogue_state_loss_scale

        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]
        asr_count = y.dim0
        if asr_valid is not None:
            required_frames = y_lens.to(device)
            if self.use_ctc:
                padded = y.pad(mode="constant", padding_value=-1).to(device)
                repeated = (padded[:, 1:] == padded[:, :-1]) & (padded[:, 1:] >= 0)
                required_frames = required_frames + repeated.sum(dim=1)
            keep = asr_valid.to(device) & (y_lens.to(device) > 0)
            keep &= encoder_out_lens >= required_frames
            indices = keep.nonzero(as_tuple=True)[0]
            encoder_out = encoder_out.index_select(0, indices)
            encoder_out_lens = encoder_out_lens.index_select(0, indices)
            y_lens = y_lens.index_select(0, indices.to(y_lens.device))
            y, _ = y.index(indices.to(device=y.device, dtype=torch.int32), axis=0,
                           need_value_indexes=False)
            asr_count = indices.numel()
        zero_asr_loss = encoder_out.sum() * 0.0

        if self.use_transducer and asr_count:
            # Compute transducer loss
            simple_loss, pruned_loss = self.forward_transducer(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                y=y.to(device),
                y_lens=y_lens,
                prune_range=prune_range,
                am_scale=am_scale,
                lm_scale=lm_scale,
            )
            if use_cr_ctc:
                simple_loss = simple_loss * 0.5
                pruned_loss = pruned_loss * 0.5
        else:
            simple_loss = pruned_loss = zero_asr_loss

        if self.use_ctc and asr_count:
            # Compute CTC loss
            targets = y.values
            if not use_cr_ctc:
                ctc_loss = self.forward_ctc(
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                    targets=targets,
                    target_lengths=y_lens,
                )
                cr_loss = torch.empty(0)
            else:
                ctc_loss, cr_loss = self.forward_cr_ctc(
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                    targets=targets,
                    target_lengths=y_lens,
                )
                ctc_loss = ctc_loss * 0.5
                cr_loss = cr_loss * 0.5
        else:
            ctc_loss = zero_asr_loss
            cr_loss = torch.empty(0)

        if self.use_attention_decoder and asr_count:
            attention_decoder_loss = self.attention_decoder.calc_att_loss(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                ys=y.to(device),
                ys_lens=y_lens.to(device),
            )
            if use_cr_ctc:
                attention_decoder_loss = attention_decoder_loss * 0.5
        else:
            attention_decoder_loss = torch.empty(0)

        losses = (
            simple_loss,
            pruned_loss,
            ctc_loss,
            attention_decoder_loss,
            cr_loss,
        )

        if not self.use_dialogue_state_classifier:
            return losses

        if return_dialogue_state_outputs:
            return losses + (dialogue_state_loss,), {
                "dialogue_state_logits": dialogue_state_logits,
                "asr_count": asr_count,
                "encoder_frames": encoder_frames,
                "selector_logits": selector_logits,
                "selector_weights": selector_weights,
            }

        if dialogue_state_labels is not None:
            return losses + (dialogue_state_loss,)

        return losses

