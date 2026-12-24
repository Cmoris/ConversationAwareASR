import math
from typing import Optional, Tuple

import k2
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder_interface import EncoderInterface
from .scaling import ScaledLinear

from utils.utils import add_sos, make_pad_mask, torch_autocast


VAP_CLASSES = 256  # 4 future bins x 2 channels, channel 0 in the high nibble


class CrossChannelLayer(nn.Module):
    """Own-history self-attention, then partner-history cross-attention.

    Both directions use the same weights and read the other lane after self-attention.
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

    def forward(self, own, mask):
        q = self.self_norm(own)
        own = own + self.dropout(self.self_attn(q, q, q, attn_mask=mask, need_weights=False)[0])
        partner = own.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        kv = self.partner_norm(partner)
        own = own + self.dropout(self.cross_attn(
            self.query_norm(own), kv, kv, attn_mask=mask, need_weights=False)[0])
        return own + self.dropout(self.ff(self.ff_norm(own)))

    def stream(self, current, history, batch, left):
        history, past_self = history
        inputs = torch.cat((history, current), dim=1)
        offset = history.size(1)
        keys = torch.arange(inputs.size(1), device=inputs.device)
        query = keys[offset:, None]
        mask = (keys > query) | (keys < query - left)
        norm = self.self_norm(inputs)
        current = current + self.self_attn(
            norm[:, offset:], norm, norm, attn_mask=mask, need_weights=False)[0]
        cache = inputs[:, -left:].contiguous()
        inputs = torch.cat((past_self, current), dim=1)
        cache = (cache, inputs[:, -left:].contiguous())
        partner = inputs.unflatten(0, (batch, 2)).flip(1).flatten(0, 1)
        kv = self.partner_norm(partner)
        current = current + self.cross_attn(
            self.query_norm(current), kv, kv, attn_mask=mask, need_weights=False)[0]
        return current + self.ff(self.ff_norm(current)), cache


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
            own = layer(own, mask)
        return own.unflatten(0, (batch, 2))

    def stream(self, lanes, state):
        if not self.layers:
            return lanes, []
        if self.left_context <= 0:
            raise ValueError("Incremental interaction requires a positive left context")
        batch = lanes.size(0)
        current = lanes.flatten(0, 1)
        if state is None:
            empty = current[:, :0]
            state = [(empty, empty)] * len(self.layers)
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
        encoder_dim: int = 384,
        decoder_dim: int = 512,
        vocab_size: int = 500,
        use_transducer: bool = True,
        use_ctc: bool = False,
        dropout: float = 0.1,
        interaction_layers: int = 4,
        interaction_heads: int = 4,
        interaction_left_context: int = 200,
        long_context_pool: int = 5,
        long_context_blocks: int = 150,
        use_local_context: bool = True,
        use_long_context: bool = True,
        turn_ids=None,
        segment_id=None,
    ):
        """V3 shared acoustic model with independent lane decoding and event gating."""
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
            )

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

        if turn_ids is None or len(turn_ids) != 4 or len(set(turn_ids)) != 4:
            raise ValueError("Expected four distinct Turn IDs")
        excluded = list(turn_ids) + ([] if segment_id is None else [segment_id])
        if any(i <= 0 or i >= vocab_size for i in excluded) or len(set(excluded)) != len(excluded):
            raise ValueError("Invalid Turn or segment ID")
        self.register_buffer("turn_ids", torch.tensor(turn_ids), persistent=False)
        self.register_buffer("excluded", torch.tensor(excluded), persistent=False)
        self.floor_head = nn.Linear(2 * encoder_dim, 2)
        self.event_input = nn.Linear(2 * encoder_dim, encoder_dim)
        if use_transducer:
            self.event_prefix = nn.Linear(joiner.output_linear.in_features, encoder_dim, bias=False)
        self.event_gate = nn.Linear(encoder_dim, 1)
        # Match a uniform vocabulary prior before the first update.
        nn.init.constant_(self.event_gate.bias, math.log(4 / (vocab_size - len(excluded))))
        self.turn_head = nn.Linear(encoder_dim, 4)
        self.vad_head = head(encoder_dim, 1)
        # VAP reads both lanes in physical order; swap the label nibbles
        # together with the channels.
        self.vap_head = head(2 * encoder_dim, VAP_CLASSES)

    def token_scores(self, logits, event, prefix=None):
        """Normalized v3 scores. The predictor distinguishes successive RNN-T
        states at one frame, including the blank immediately after a Turn.
        """
        if prefix is not None:
            event = event + self.event_prefix(prefix)
        r = F.silu(event)
        gate = self.event_gate(r).float()
        turns = F.logsigmoid(gate) + self.turn_head(r).float().log_softmax(-1)
        # Finite mask avoids inf - inf in k2 and cuDNN backward.
        text = logits.float().index_fill(-1, self.excluded, -1e30)
        scores = text.log_softmax(-1) + F.logsigmoid(-gate)
        return scores.index_copy(-1, self.turn_ids, turns)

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
        event: torch.Tensor,
        use_cr_ctc: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute gated CTC and optional symmetric consistency loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          targets:
            Target Tensor of shape (sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
        """
        # Normalize text and Turn probabilities once, after masking reserved symbols.
        ctc_output = self.token_scores(self.ctc_output(encoder_out), event)

        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs=ctc_output.permute(1, 0, 2),  # (T, N, C)
            targets=targets.cpu(),
            input_lengths=encoder_out_lens.cpu(),
            target_lengths=target_lengths.cpu(),
            reduction="sum",
        )
        if not use_cr_ctc:
            return ctc_loss, ctc_loss.new_zeros(())

        # Rows are [view1(A,B,...), view2(A,B,...)], after ASR filtering.
        first, second = ctc_output.chunk(2)
        keep = ~make_pad_mask(encoder_out_lens[:first.size(0)], first.size(1)).to(first.device)
        def divergence(scores, target):
            kl = F.kl_div(scores, target.detach(), reduction="none", log_target=True)
            return kl.sum(-1).masked_fill(~keep, 0.0).sum()

        cr_loss = divergence(first, second) + divergence(second, first)
        return ctc_loss * 0.5, cr_loss * 0.5

    def forward_transducer(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        y: k2.RaggedTensor,
        y_lens: torch.Tensor,
        event: torch.Tensor,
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
        logits = self.token_scores(logits, event.unsqueeze(2), lm_pruned)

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
        return self.dialogue_heads(z, lengths, lanes.masked_fill(padding[:, None, :, None], 0.0))

    def dialogue_heads(self, z, lengths, lanes):
        return {
            "encoder_out": lanes,
            "event": self.event_input(torch.cat((lanes, z), dim=-1)),
            "floor_logits": self.floor_head(torch.cat((z, z.flip(1)), dim=-1)),
            "vad_logits": self.vad_head(z).squeeze(-1),
            "vap_logits": self.vap_head(torch.cat([z[:, 0], z[:, 1]], dim=-1)),
            "lengths": lengths,
        }

    def stream_dialogue(self, lanes, state=None):
        if self.training:
            raise RuntimeError("Streaming requires evaluation mode")
        local, long = state if state is not None else (None, None)
        z, local = self.interaction.stream(lanes, local)
        if self.long_context is not None:
            z, long = self.long_context.stream(z, long)
        lengths = lanes.new_full((lanes.size(0),), lanes.size(2), dtype=torch.long)
        return self.dialogue_heads(self.interaction_norm(z), lengths, lanes), (local, long)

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
        asr_valid: Optional[torch.Tensor] = None,
        encoder_aux_loss_scale: float = 0.0,
        vad_labels: Optional[torch.Tensor] = None,
        vap_labels: Optional[torch.Tensor] = None,
        floor_labels: Optional[torch.Tensor] = None,
        use_cr_ctc: bool = False,
        cr_inputs: Optional[torch.Tensor] = None,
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
        if use_cr_ctc:
            if not self.use_ctc:
                raise ValueError("CR-CTC requires a CTC head")
            # Duplicate entire pairs before flattening physical lanes. Without
            # SpecAugment the two views still have independent dropout.
            x = torch.cat((x, x if cr_inputs is None else cr_inputs))
            x_lens = x_lens.repeat(2)
            y = k2.ragged.cat([y, y], axis=0)
            if asr_valid is not None:
                asr_valid = asr_valid.repeat(2, 1)
            encoder_aux_loss_scale *= 0.5

        x, x_lens = self._prepare_encoder_input(x, x_lens)
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert y.num_axes == 2, y.num_axes

        assert x.size(0) == x_lens.size(0) == y.dim0, (x.shape, x_lens.shape, y.dim0)

        device = x.device
        encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens, encoder_aux_loss_scale)
        lengths = encoder_out_lens[::2]
        out = self.forward_dialogue(encoder_out.unflatten(0, (-1, 2)), lengths)
        pairs = lengths.numel() // 2 if use_cr_ctc else lengths.numel()
        encoder_frames = lengths[:pairs].sum()
        frames = out["encoder_out"].size(2)
        valid = ~make_pad_mask(lengths, frames).to(device)
        valid = valid[:, None, :].expand(-1, 2, -1)  # (B, 2, U)

        def frame_loss(logits, labels, binary=False):
            if labels is None:
                return logits.sum() * 0.0
            if use_cr_ctc:
                labels = torch.cat((labels, labels))
            labels = self._fit_frames(labels.to(device), frames)
            keep = (labels != -100) & (valid if labels.ndim == 3 else valid[:, 0])
            if not keep.any():
                return logits.sum() * 0.0
            if binary:
                return F.binary_cross_entropy_with_logits(logits[keep].float(), labels[keep].float())
            return F.cross_entropy(logits[keep].float(), labels[keep].long())

        vad_loss = frame_loss(out["vad_logits"], vad_labels, binary=True)
        vap_loss = frame_loss(out["vap_logits"], vap_labels)
        floor_loss = frame_loss(out["floor_logits"], floor_labels)
        event = out["event"].flatten(0, 1)
        encoder_out = out["encoder_out"].flatten(0, 1)
        encoder_out_lens = lengths.repeat_interleave(2)
        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]
        asr_count = y.dim0
        if asr_valid is not None:
            asr_valid = asr_valid.to(device).flatten()
            required_frames = y_lens.to(device)
            if self.use_ctc:
                padded = y.pad(mode="constant", padding_value=-1).to(device)
                repeated = (padded[:, 1:] == padded[:, :-1]) & (padded[:, 1:] >= 0)
                required_frames = required_frames + repeated.sum(dim=1)
            keep = asr_valid.bool() & (encoder_out_lens >= required_frames)
            indices = keep.nonzero(as_tuple=True)[0]
            event = event.index_select(0, indices)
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
                event=event,
            )
        else:
            simple_loss = pruned_loss = zero_asr_loss

        if use_cr_ctc:
            simple_loss = simple_loss * 0.5
            pruned_loss = pruned_loss * 0.5
        ctc_loss = cr_loss = zero_asr_loss
        if self.use_ctc and asr_count:
            ctc_loss, cr_loss = self.forward_ctc(
                encoder_out, encoder_out_lens, y.values, y_lens, event, use_cr_ctc
            )

        return {
            "simple_loss": simple_loss,
            "pruned_loss": pruned_loss,
            "ctc_loss": ctc_loss,
            "cr_loss": cr_loss,
            "vad_loss": vad_loss,
            "vap_loss": vap_loss,
            "floor_loss": floor_loss,
            "asr_count": asr_count // 2 if use_cr_ctc else asr_count,
            "encoder_frames": encoder_frames,
        }

