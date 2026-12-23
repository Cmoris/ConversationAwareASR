from typing import Optional, Tuple

import k2
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder_interface import EncoderInterface
from lhotse.dataset import SpecAugment
from .scaling import ScaledLinear

from utils.utils import add_sos, make_pad_mask, time_warp, torch_autocast


VAP_CLASSES = 256  # 4 future bins x 2 channels, channel 0 in the high nibble


class CrossChannelLayer(nn.Module):
    """Own-history self-attention, then partner-history cross-attention.

    Z^A = H^A + Attn(H^A, H^B_{<=t}); the B direction uses the same weights.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.query_norm = nn.LayerNorm(dim)
        self.partner_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, own, partner, mask):
        q = self.self_norm(own)
        own = own + self.dropout(self.self_attn(q, q, q, attn_mask=mask, need_weights=False)[0])
        kv = self.partner_norm(partner)
        own = own + self.dropout(self.cross_attn(
            self.query_norm(own), kv, kv, attn_mask=mask, need_weights=False)[0])
        return own + self.dropout(self.ff(self.ff_norm(own)))

    def stream(self, current, history, batch, left):
        inputs = torch.cat((history, current), dim=1)
        offset = history.size(1)
        keys = torch.arange(inputs.size(1), device=inputs.device)
        query = keys[offset:, None]
        mask = (keys > query) | (keys < query - left)
        norm = self.self_norm(inputs)
        current = current + self.self_attn(
            norm[:, offset:], norm, norm, attn_mask=mask, need_weights=False)[0]
        partner = inputs.unflatten(0, (batch, 2)).flip(1).flatten(0, 1)
        kv = self.partner_norm(partner)
        current = current + self.cross_attn(
            self.query_norm(current), kv, kv, attn_mask=mask, need_weights=False)[0]
        return current + self.ff(self.ff_norm(current)), inputs[:, -left:].contiguous()


class CrossChannelInteraction(nn.Module):
    """Causal two-lane interaction, (B, 2, U, C) -> (B, 2, U, C).

    Both directions are computed in parallel from the previous layer, so
    swapping the physical channels swaps the outputs. Frame t only reads
    frames in [t - left_context, t] of both lanes; padded frames are never
    visible to valid frames.
    """

    def __init__(self, dim: int, num_layers: int = 4, num_heads: int = 4,
                 left_context: int = 750, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            CrossChannelLayer(dim, num_heads, dropout) for _ in range(num_layers)
        )
        self.left_context = left_context

    def forward(self, lanes: torch.Tensor) -> torch.Tensor:
        if not self.layers:
            return lanes
        batch, _, frames, _ = lanes.shape
        t = torch.arange(frames, device=lanes.device)
        mask = t[None, :] > t[:, None]  # True = not allowed
        if self.left_context > 0:
            mask |= t[None, :] < t[:, None] - self.left_context
        own = lanes.flatten(0, 1)  # lanes ordered b0c0, b0c1, ...
        for layer in self.layers:
            partner = own.unflatten(0, (batch, 2)).flip(1).flatten(0, 1)
            own = layer(own, partner, mask)
        return own.unflatten(0, (batch, 2))

    def stream(self, lanes, state):
        if not self.layers:
            return lanes, []
        if self.left_context <= 0:
            raise ValueError("Incremental interaction requires a positive left context")
        batch = lanes.size(0)
        current = lanes.flatten(0, 1)
        if state is None:
            state = [current[:, :0]] * len(self.layers)
        next_state = []
        for layer, history in zip(self.layers, state):
            current, history = layer.stream(current, history, batch, self.left_context)
            next_state.append(history)
        return current.unflatten(0, (batch, 2)), next_state


class LongContextBranch(nn.Module):
    """Low-rate (25 Hz / pool = 5 Hz) history of both lanes, (B, 2, U, C) -> (B, 2, U, C).

    Every `pool` frames of each lane are averaged into one block. Frame t
    reads only complete blocks, i.e. block j with pool*j + pool - 1 <= t,
    and at most `history_blocks` of them, so a block result is never
    written back to frames before its last frame. Each lane reads its own
    and the partner's blocks, distinguished by learned role embeddings;
    the weights are shared, so swapping the channels swaps the outputs.
    Frames before the first complete block get a zero update.
    """

    def __init__(self, dim: int, num_heads: int = 4, pool: int = 5,
                 history_blocks: int = 150, dropout: float = 0.1):
        super().__init__()
        self.pool = pool
        self.history_blocks = history_blocks
        self.block_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.role = nn.Parameter(torch.zeros(2, dim))  # own, partner
        nn.init.normal_(self.role, std=0.02)
        self.query_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, lanes: torch.Tensor) -> torch.Tensor:
        batch, _, frames, dim = lanes.shape
        num_blocks = frames // self.pool
        if num_blocks == 0:
            return lanes
        blocks = lanes[:, :, :num_blocks * self.pool].unflatten(2, (num_blocks, self.pool))
        blocks = self.block_proj(blocks.mean(dim=3))  # (B, 2, N, C)
        own = blocks + self.role[0]
        partner = blocks.flip(1) + self.role[1]
        keys = torch.cat([own, partner], dim=2).flatten(0, 1)  # (2B, 2N, C)

        t = torch.arange(frames, device=lanes.device)[:, None]
        j = torch.arange(num_blocks, device=lanes.device)[None, :]
        done = (t + 1) // self.pool  # complete blocks visible at frame t
        allowed = j < done
        if self.history_blocks > 0:
            allowed &= j >= done - self.history_blocks
        has_key = allowed.any(dim=1)  # (U,)
        # Rows without a complete block see block 0; their output is zeroed.
        allowed[:, 0] |= ~has_key
        mask = ~allowed.repeat(1, 2)  # same rule for own and partner blocks

        query = lanes.flatten(0, 1)
        out = self.attn(self.query_norm(query), keys, keys, attn_mask=mask, need_weights=False)[0]
        out = out * has_key[None, :, None].to(out.dtype)
        query = query + self.dropout(out)
        update = self.dropout(self.ff(self.ff_norm(query))) * has_key[None, :, None].to(out.dtype)
        return (query + update).unflatten(0, (batch, 2))

    def stream(self, lanes, state):
        if self.history_blocks <= 0:
            raise ValueError("Incremental long context requires a positive block limit")
        batch, _, frames, _ = lanes.shape
        if state is None:
            state = (lanes[:, :, :0], lanes[:, :, :0])
        partial, history = state
        inputs = torch.cat((partial, lanes), dim=2)
        complete = inputs.size(2) // self.pool
        consumed = complete * self.pool
        tail = inputs[:, :, consumed:].contiguous()
        if complete:
            projected = self.block_proj(inputs[:, :, :consumed].unflatten(
                2, (complete, self.pool)).mean(dim=3))
            blocks = torch.cat((history, projected), dim=2)
        else:
            blocks = history
        if not blocks.size(2):
            return lanes, (tail, blocks)
        done = history.size(2) + (partial.size(2) + 1 + torch.arange(
            frames, device=lanes.device)[:, None]) // self.pool
        indices = torch.arange(blocks.size(2), device=lanes.device)[None, :]
        allowed = (indices < done) & (indices >= done - self.history_blocks)
        has_key = allowed.any(dim=1)
        allowed[:, 0] |= ~has_key
        keys = torch.cat((blocks + self.role[0], blocks.flip(1) + self.role[1]),
                         dim=2).flatten(0, 1)
        query = lanes.flatten(0, 1)
        out = self.attn(self.query_norm(query), keys, keys,
                        attn_mask=~allowed.repeat(1, 2), need_weights=False)[0]
        gate = has_key[None, :, None].to(out.dtype)
        query = query + out * gate
        result = query + self.ff(self.ff_norm(query)) * gate
        return result.unflatten(0, (batch, 2)), (
            tail, blocks[:, :, -self.history_blocks:].contiguous())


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
        dropout: float = 0.1,
        interaction_layers: int = 4,
        interaction_heads: int = 4,
        interaction_left_context: int = 200,
        long_context_pool: int = 5,
        long_context_blocks: int = 150,
        use_local_context: bool = True,
        use_long_context: bool = True,
        use_boundary: bool = True,
    ):
        """Two-lane streaming ASR with causal cross-channel interaction.

        Each physical channel is one lane. The shared encoder runs per lane,
        the 25 Hz interaction module lets each lane read the recent history
        of both lanes (interaction_left_context frames), and a 5 Hz branch
        reads pooled complete blocks of both lanes over a longer history
        (long_context_blocks; 0 pool disables it). use_local_context /
        use_long_context switch the two branches off for ablations; with
        both off the lanes do not see each other. Every head below is
        shared by both lanes:
          - ASR (RNN-T and/or CTC): one transcript per lane. Each segment
            ends with a turn tag token, so segment ends and turns are
            decoded as part of the transcript.
          - VAD (B, 2, U): current speech activity per lane.
          - VAP (B, U, 256): future activity of both lanes.
        Floor is not predicted; it is reduced from the per-lane events.

        A joint CTC & Transducer ASR model.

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

        self.interaction = CrossChannelInteraction(
            encoder_dim, interaction_layers if use_local_context else 0,
            interaction_heads, interaction_left_context, dropout,
        )
        self.long_context = (
            LongContextBranch(encoder_dim, interaction_heads, long_context_pool,
                              long_context_blocks, dropout)
            if use_long_context and long_context_pool > 0 else None
        )
        self.interaction_norm = nn.LayerNorm(encoder_dim)

        def head(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, encoder_dim), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(encoder_dim, out_dim),
            )

        self.vad_head = head(encoder_dim, 1)
        self.boundary_head = head(encoder_dim, 1) if use_boundary else None
        # VAP reads both lanes in physical order; swap the label nibbles
        # together with the channels.
        self.vap_head = head(2 * encoder_dim, VAP_CLASSES)

    def _prepare_encoder_input(self, x, x_lens):
        """(B, 2, T, F) channel pairs -> (2B, T, F) lanes ordered b0c0, b0c1, ..."""
        if x.ndim != 4 or x.size(1) != 2:
            raise ValueError(f"Expected two-channel Fbanks (B, 2, T, F), got {x.shape}")
        x = x.flatten(0, 1)
        x_lens = x_lens.repeat_interleave(2)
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
        # A batch of only empty targets gives S = 0, and k2 pruning then needs
        # S >= 1. Pad one column; boundary keeps the true lengths.
        if sos_y_padded.size(1) < 2:
            sos_y_padded = nn.functional.pad(sos_y_padded, (0, 1), value=blank_id)

        # decoder_out: [B, S + 1, decoder_dim]
        decoder_out = self.decoder(sos_y_padded)

        # Note: y does not start with SOS
        # y_padded : [B, S]
        y_padded = y.pad(mode="constant", padding_value=0)
        if y_padded.size(1) < 1:
            y_padded = nn.functional.pad(y_padded, (0, 1), value=0)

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

    def forward_dialogue(self, lanes: torch.Tensor, lengths: torch.Tensor) -> dict:
        """Apply the causal interaction and all per-lane heads.

        Args:
          lanes: (B, 2, U, C) encoder outputs in physical channel order.
          lengths: (B,) valid frames, shared by both lanes.
        Returns a dict with
          encoder_out (B, 2, U, C) for the shared ASR heads, lengths (B,),
          vad_logits (B, 2, U), vap_logits (B, U, 256).
        """
        padding = make_pad_mask(lengths, lanes.size(2)).to(lanes.device)
        z = self.interaction(lanes)
        if self.long_context is not None:
            z = self.long_context(z)
        z = self.interaction_norm(z)
        z = z.masked_fill(padding[:, None, :, None], 0.0)
        return self.dialogue_heads(z, lengths)

    def dialogue_heads(self, z, lengths):
        result = {
            "encoder_out": z,
            "lengths": lengths,
            "vad_logits": self.vad_head(z).squeeze(-1),
            "vap_logits": self.vap_head(torch.cat([z[:, 0], z[:, 1]], dim=-1)),
        }
        if self.boundary_head is not None:
            result["boundary_logits"] = self.boundary_head(z).squeeze(-1)
        return result

    def stream_dialogue(self, lanes, state=None):
        if self.training:
            raise RuntimeError("Streaming requires evaluation mode")
        local, long = state if state is not None else (None, None)
        z, local = self.interaction.stream(lanes, local)
        if self.long_context is not None:
            z, long = self.long_context.stream(z, long)
        lengths = lanes.new_full((lanes.size(0),), lanes.size(2), dtype=torch.long)
        return self.dialogue_heads(self.interaction_norm(z), lengths), (local, long)

    def encode_for_inference(self, x, x_lens) -> dict:
        """(B, 2, T, F) inputs -> outputs of :meth:`forward_dialogue`."""
        x, x_lens = self._prepare_encoder_input(x, x_lens)
        encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens)
        return self.forward_dialogue(encoder_out.unflatten(0, (-1, 2)), encoder_out_lens[::2])

    @staticmethod
    def _fit_frames(labels: torch.Tensor, frames: int) -> torch.Tensor:
        """Crop or pad (with -100) frame labels to the encoder length."""
        if labels.size(-1) >= frames:
            return labels[..., :frames]
        pad = labels.new_full(labels.shape[:-1] + (frames - labels.size(-1),), -100)
        return torch.cat([labels, pad], dim=-1)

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
        asr_valid: Optional[torch.Tensor] = None,
        encoder_aux_loss_scale: float = 0.0,
        vad_labels: Optional[torch.Tensor] = None,
        vap_labels: Optional[torch.Tensor] = None,
        boundary_labels: Optional[torch.Tensor] = None,
        boundary_pos_weight: float = 5.0,
    ) -> dict:
        """
        Args:
          x: (B, 2, T, F) inputs, x_lens: (B,).
          y: ragged transcripts with 2B rows ordered b0c0, b0c1, ...; a valid
            lane may have an empty transcript (no speech in the window).
          asr_valid: (B, 2) lanes whose transcript is complete.
          vad_labels: (B, 2, U) and vap_labels: (B, U) frame labels at the
            encoder frame rate with -100 ignored.
        Returns a dict of losses (ASR summed, VAD/VAP averaged over valid
        labels) and counters.
        """
        x, x_lens = self._prepare_encoder_input(x, x_lens)
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert y.num_axes == 2, y.num_axes

        assert x.size(0) == x_lens.size(0) == y.dim0, (x.shape, x_lens.shape, y.dim0)

        device = x.device
        lane_labels = [asr_valid, vad_labels, vap_labels]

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
            lane_labels = [None if t is None else torch.cat([t, t]) for t in lane_labels]
        asr_valid, vad_labels, vap_labels = [
            None if t is None else t.to(device) for t in lane_labels]

        encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens, encoder_aux_loss_scale)
        lengths = encoder_out_lens[::2]
        out = self.forward_dialogue(encoder_out.unflatten(0, (-1, 2)), lengths)
        encoder_frames = lengths.sum()
        frames = out["encoder_out"].size(2)
        valid = ~make_pad_mask(lengths, frames).to(device)
        valid = valid[:, None, :].expand(-1, 2, -1)  # (B, 2, U)

        def masked(labels):
            if labels is None:
                return None
            labels = self._fit_frames(labels, frames)
            if labels.dim() == 3:
                return labels.masked_fill(~valid, -100)
            return labels.masked_fill(~valid[:, 0], -100)

        def bce(logits, labels, pos_weight=None):
            if labels is None or not (labels != -100).any():
                return logits.sum() * 0.0
            keep = labels != -100
            return F.binary_cross_entropy_with_logits(
                logits[keep].float(), labels[keep].float(),
                pos_weight=pos_weight, reduction="mean")

        vad_labels, vap_labels = map(masked, (vad_labels, vap_labels))
        vad_loss = bce(out["vad_logits"], vad_labels)
        boundary_loss = encoder_out.sum() * 0.0
        if self.boundary_head is not None:
            boundary_loss = bce(out["boundary_logits"], masked(
                None if boundary_labels is None else boundary_labels.to(device)),
                encoder_out.new_tensor(boundary_pos_weight, dtype=torch.float32))
        vap_loss = out["vap_logits"].sum() * 0.0
        if vap_labels is not None and (vap_labels != -100).any():
            vap_loss = F.cross_entropy(out["vap_logits"].float().flatten(0, 1),
                                       vap_labels.long().flatten(), ignore_index=-100)

        encoder_out = out["encoder_out"].flatten(0, 1)
        encoder_out_lens = lengths.repeat_interleave(2)
        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]
        asr_count = y.dim0
        if asr_valid is not None:
            asr_valid = asr_valid.flatten()
            required_frames = y_lens.to(device)
            if self.use_ctc:
                padded = y.pad(mode="constant", padding_value=-1).to(device)
                repeated = (padded[:, 1:] == padded[:, :-1]) & (padded[:, 1:] >= 0)
                required_frames = required_frames + repeated.sum(dim=1)
            keep = asr_valid.bool() & (encoder_out_lens >= required_frames)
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

        return {
            "simple_loss": simple_loss,
            "pruned_loss": pruned_loss,
            "ctc_loss": ctc_loss,
            "attention_decoder_loss": attention_decoder_loss,
            "cr_loss": cr_loss,
            "vad_loss": vad_loss,
            "boundary_loss": boundary_loss,
            "vap_loss": vap_loss,
            "asr_count": asr_count,
            "encoder_frames": encoder_frames,
        }

