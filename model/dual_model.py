from typing import NamedTuple, Optional, Tuple

import k2
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder_interface import EncoderInterface
from .scaling import ScaledLinear

from utils.utils import add_sos, make_pad_mask, torch_autocast


def reduce_event(previous, speaker, turn, text):
    """Reduce one confirmed, ordered event. Group simultaneous ends upstream."""
    if speaker not in ("A", "B"):
        raise ValueError("invalid channel")
    if turn == "backchannel":
        return previous, "", "feedback"
    if turn in ("complete", "incomplete", "wait"):
        return speaker, text, "main"
    return previous, "", "unresolved"


def vap_targets(vad):
    """[B,T,2] activity per 40 ms interval -> future codes at interval ends.

    Frame t observes through interval t, so its target starts at t+1.
    Missing activity or an incomplete two-second horizon gives -100.
    """
    if vad.ndim != 3 or vad.size(-1) != 2:
        raise ValueError("Expected [B,T,2] VAD")
    targets = vad.new_full(vad.shape[:2], -100, dtype=torch.long)
    if vad.size(1) <= 50:
        return targets
    future = vad[:, 1:].float().unfold(1, 50, 1)
    valid = ((future >= 0) & (future <= 1)).all(-1).all(-1)
    code = torch.zeros_like(targets[:, :-50])
    for channel in range(2):
        for start, end in ((0, 5), (5, 15), (15, 30), (30, 50)):
            active = future[:, :, channel, start:end].mean(-1) > 0.5
            code = (code << 1) | active.long()
    targets[:, :-50] = code.masked_fill(~valid, -100)
    return targets


class AttentionHistory(NamedTuple):
    own: torch.Tensor
    cross: torch.Tensor


class InteractionCache(NamedTuple):
    local: Tuple[AttentionHistory, ...]
    long: Optional[AttentionHistory]
    pending: torch.Tensor  # 0..4 local frames, never exposed as a pooled block
    latest: torch.Tensor   # most recently completed long-context output


def _causal_attention(attn, query, memory, history_frames):
    """Limit both the visible history and the size of each attention matrix."""
    past = memory.size(1) - query.size(1)
    outputs = []
    # Each tile sees its left context and the current tile, including during
    # full-session training. Mask future keys within the tile as well.
    for start in range(0, query.size(1), 128):
        q = query[:, start:start + 128]
        offset = past + start
        left = max(0, offset - history_frames)
        kv = memory[:, left:offset + q.size(1)]
        times = torch.arange(q.size(1), device=q.device) + offset
        age = times[:, None] - torch.arange(left, left + kv.size(1), device=q.device)
        mask = (age < 0) | (age > history_frames)
        update, _ = attn(q, kv, kv, attn_mask=mask, need_weights=False)
        outputs.append(update)
    return torch.cat(outputs, dim=1)


class CausalInteraction(nn.Module):
    """Self attention on each lane, then symmetric cross attention and FFN."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x, history_frames, cache=None, *, return_cache=True):
        q = self.self_norm(x)
        own = q if cache is None else torch.cat((cache.own, q), dim=1)
        x = x + self.dropout(_causal_attention(self.self_attn, q, own, history_frames))

        # Both directions read post-self-attention features from the same stage.
        q = self.cross_norm(x)
        cross = q if cache is None else torch.cat((cache.cross, q), dim=1)
        other = cross.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        x = x + self.dropout(_causal_attention(self.cross_attn, q, other, history_frames))
        next_cache = None
        if return_cache:
            next_cache = AttentionHistory(
                own[:, -history_frames:].detach().clone(),
                cross[:, -history_frames:].detach().clone(),
            )
        return x + self.ffn(x), next_cache


class LongContext(nn.Module):
    """Pool complete 200 ms blocks and hold the last result on the 25 Hz grid."""

    block_size = 5

    def __init__(self, dim, heads, dropout, history_steps):
        super().__init__()
        self.history_steps = history_steps
        self.interaction = CausalInteraction(dim, heads, dropout)
        self.gate = nn.Linear(2 * dim, dim)

    def forward(self, local, cache, *, return_cache):
        pending = local[:, :0] if cache is None else cache.pending
        latest = torch.zeros_like(local[:, :1]) if cache is None else cache.latest
        history = None if cache is None else cache.long
        frames = torch.cat((pending, local), dim=1)
        complete = frames.size(1) // self.block_size * self.block_size
        if complete:
            blocks = frames[:, :complete].unflatten(1, (-1, self.block_size)).mean(dim=2)
            updates, history = self.interaction(
                blocks, self.history_steps, history, return_cache=return_cache
            )
            # Index 0 selects the previous result. Block 1 becomes visible
            # at the fifth input frame, block 2 at the tenth, and so on.
            counts = (torch.arange(local.size(1), device=local.device)
                      + pending.size(1) + 1) // self.block_size
            context = torch.cat((latest, updates), dim=1).index_select(1, counts)
            latest = updates[:, -1:]
        else:
            context = latest.expand_as(local)
        gate = torch.sigmoid(self.gate(torch.cat((local, context), dim=-1)))
        fused = local + gate * context
        if not return_cache:
            return fused, None
        return fused, (history, frames[:, complete:].detach().clone(), latest.detach().clone())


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
        interaction_heads: int = 4,
        interaction_dropout: float = 0.1,
        interaction_layers: int = 4,
        history_frames: int = 100,
        long_history_steps: int = 150,
    ):
        """Shared two-lane CTC & Transducer with causal interaction.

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
        # Zipformer ConvNeXt sees three additional 50 Hz frames to the right.
        # Shift its input into the past and discard those extra outputs.
        convnext = getattr(encoder_embed, "convnext", None)
        self.frontend_lookahead = (
            convnext.depthwise_conv.padding[0] if convnext is not None else 0
        )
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

        if min(interaction_layers, history_frames, long_history_steps) < 1:
            raise ValueError("Interaction depth and history sizes must be positive")
        self.history_frames = history_frames
        self.interaction = nn.ModuleList(
            CausalInteraction(encoder_dim, interaction_heads, interaction_dropout)
            for _ in range(interaction_layers)
        )
        self.long_context = LongContext(
            encoder_dim, interaction_heads, interaction_dropout, long_history_steps
        )
        self.frame_head = nn.Linear(encoder_dim, 2)  # boundary, VAD
        self.vap_head = nn.Sequential(
            nn.Linear(2 * encoder_dim, encoder_dim), nn.SiLU(),
            nn.Linear(encoder_dim, 256),
        )

    def _prepare_lanes(self, x, x_lens):
        if x.ndim != 4 or x.size(1) != 2 or x_lens.shape != (x.size(0),):
            raise ValueError("Expected [B,2,T,F] and [B] lengths")
        if (x_lens <= 0).any() or (x_lens > x.size(2)).any():
            raise ValueError("Invalid Fbank lengths")
        x = x.flatten(0, 1)
        lengths = x_lens.to(x.device).repeat_interleave(2)
        x = x[:, :lengths.max()]
        padding = torch.arange(x.size(1), device=x.device) >= lengths[:, None]
        x = x.masked_fill(padding.unsqueeze(-1), -23.02585)
        left = 7 + 2 * self.frontend_lookahead
        return F.pad(x, (0, 0, left, 0), value=-23.02585), lengths + left

    def interact(self, states, lengths, cache=None, *, return_cache=True):
        """Process [B,2,T,D] encoder frames. Pass returned cache per live session.

        Incremental batches must be synchronized, with padding only at EOF.
        The acoustic encoder and decoder manage their own per-lane caches.
        """
        if states.ndim != 4 or states.size(1) != 2:
            raise ValueError("Expected [B,2,T,D] encoder states")
        x = states.flatten(0, 1)
        if cache is not None and len(cache.local) != len(self.interaction):
            raise ValueError("Expected one local cache per interaction layer")
        local_cache = []
        for i, layer in enumerate(self.interaction):
            history = None if cache is None else cache.local[i]
            x, updated = layer(x, self.history_frames, history, return_cache=return_cache)
            if return_cache:
                local_cache.append(updated)
        x, long_cache = self.long_context(x, cache, return_cache=return_cache)
        next_cache = InteractionCache(tuple(local_cache), *long_cache) if return_cache else None
        t = torch.arange(x.size(1), device=x.device)
        # Causality already excludes all right padding for valid queries.
        x = x.unflatten(0, (-1, 2))
        valid = t < lengths.to(x.device)[:, None]
        x = x.masked_fill(~valid[:, None, :, None], 0)
        boundary, vad = self.frame_head(x.transpose(1, 2)).unbind(-1)
        # Score both orders with the same parameters. Swapping lanes swaps
        # the high and low nibbles of the joint activity class.
        ordered = torch.cat((x, x.flip(1)), dim=-1)
        ab, ba = self.vap_head(ordered).unbind(1)
        vap = (ab + ba.unflatten(-1, (16, 16)).transpose(-1, -2).flatten(-2)) * 0.5
        return {
            "encoder_out": x, "lengths": lengths, "valid": valid,
            "boundary_logits": boundary, "vad_logits": vad, "vap_logits": vap,
        }, next_cache

    def encode_dual(self, x, x_lens, encoder_aux_loss_scale=0.0):
        """V2 full input. Outputs are channel-first for ASR and time-first for tasks."""
        features, lengths = self._prepare_lanes(x, x_lens)
        states, lengths = self.forward_encoder(features, lengths, encoder_aux_loss_scale)
        outputs, _ = self.interact(
            states.unflatten(0, (-1, 2)), lengths[::2], return_cache=False
        )
        return outputs

    @staticmethod
    def auxiliary_losses(outputs, boundary, vad, vap, boundary_pos_weight):
        """Encoder-grid labels. Negative entries are unknown. VAP may use extra context."""
        valid = outputs["valid"]

        def binary(logits, labels, weight):
            if labels is None:
                return logits.new_zeros(())
            labels = labels.to(logits.device)
            if labels.shape != logits.shape:
                raise ValueError("Expected [B,T,2] labels on the encoder grid")
            keep = valid.unsqueeze(-1) & (labels >= 0)
            return F.binary_cross_entropy_with_logits(
                logits[keep].float(), labels[keep].float(),
                pos_weight=logits.new_tensor(weight).float(), reduction="sum",
            ) / keep.sum().clamp_min(1)

        boundary_loss = binary(outputs["boundary_logits"], boundary, boundary_pos_weight)
        vad_loss = binary(outputs["vad_logits"], vad, 1.0)
        logits = outputs["vap_logits"]
        if vap is None and vad is not None:
            activity = vad.to(logits.device, dtype=torch.float32)
            vap = vap_targets(activity.masked_fill(~valid.unsqueeze(-1), -100))
        vap_loss = logits.new_zeros(())
        if vap is not None:
            if vap.shape != valid.shape:
                raise ValueError("Expected [B,T] VAP codes")
            vap = vap.to(logits.device, dtype=torch.long)
            keep = valid & (vap >= 0)
            vap_loss = F.cross_entropy(
                logits[keep].float(), vap[keep], reduction="sum"
            ) / keep.sum().clamp_min(1)
        return boundary_loss, vad_loss, vap_loss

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

        if self.frontend_lookahead:
            x = x[:, :-self.frontend_lookahead]
            x_lens = x_lens - self.frontend_lookahead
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

        if y_padded.size(1) == 0:
            # k2 pruning needs two symbol positions. Silence has a single
            # possible alignment, with one blank at each valid frame.
            logits = self.joiner(encoder_out.unsqueeze(2), decoder_out.unsqueeze(1))
            blank = logits.squeeze(2).float().log_softmax(-1)[..., blank_id]
            valid = torch.arange(blank.size(1), device=blank.device) < encoder_out_lens[:, None]
            return simple_loss, -blank[valid].sum()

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

    def encode_for_inference(self, x, x_lens):
        """Return both lanes, frame logits and optional CTC log probabilities."""
        outputs = self.encode_dual(x, x_lens)
        if self.use_ctc:
            outputs["ctc_log_probs"] = self.ctc_output(outputs["encoder_out"])
        return outputs

    def forward(
        self,
        x: torch.Tensor,
        x_lens: torch.Tensor,
        y: k2.RaggedTensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        return_aux_outputs: bool = False,
        asr_valid: Optional[torch.Tensor] = None,
        encoder_aux_loss_scale: float = 0.0,
        *,
        boundary_labels=None,
        vad_labels=None,
        vap_labels=None,
        boundary_pos_weight=1.0,
        boundary_scale=0.2,
        vad_scale=0.2,
        vap_scale=0.3,
    ):
        """V2 takes 2B ragged rows A0,B0,A1,B1,... with Turn IDs in the vocabulary.

        Returns simple RNN-T, pruned RNN-T, CTC, attention and auxiliary losses.
        Set return_aux_outputs for frame logits and individual auxiliary terms.
        """
        if y.num_axes != 2 or y.dim0 != 2 * x.size(0):
            raise ValueError("Expected two ASR+Turn target rows per session (A0,B0,...)")
        outputs = self.encode_dual(x, x_lens, encoder_aux_loss_scale)
        boundary, vad, vap = self.auxiliary_losses(
            outputs, boundary_labels, vad_labels, vap_labels, boundary_pos_weight
        )
        auxiliary = boundary_scale * boundary + vad_scale * vad + vap_scale * vap
        if asr_valid is not None:
            asr_valid = asr_valid.reshape(-1)
            if asr_valid.numel() != y.dim0:
                raise ValueError("Expected one ASR validity flag per lane")
        losses, count = self._asr_losses(
            outputs["encoder_out"].flatten(0, 1), outputs["lengths"].repeat_interleave(2),
            y, asr_valid, prune_range, am_scale, lm_scale,
        )
        losses = tuple(loss * 0.5 for loss in losses) + (auxiliary,)
        if return_aux_outputs:
            outputs.update(boundary_loss=boundary, vad_loss=vad, vap_loss=vap,
                           asr_count=count, encoder_frames=outputs["lengths"].sum())
            return losses, outputs
        return losses

    def _asr_losses(self, encoder_out, encoder_out_lens, y, asr_valid,
                    prune_range, am_scale, lm_scale):
        device = encoder_out.device
        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]
        asr_count = y.dim0
        if asr_valid is not None or self.use_ctc:
            required_frames = y_lens.to(device)
            if self.use_ctc:
                padded = y.pad(mode="constant", padding_value=-1).to(device)
                repeated = (padded[:, 1:] == padded[:, :-1]) & (padded[:, 1:] >= 0)
                required_frames = required_frames + repeated.sum(dim=1)
            keep = encoder_out_lens >= required_frames
            if asr_valid is not None:
                keep &= asr_valid.to(device, dtype=torch.bool)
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
        else:
            simple_loss = pruned_loss = zero_asr_loss

        ctc_loss = zero_asr_loss
        if self.use_ctc and asr_count:
            ctc_loss = self.forward_ctc(encoder_out, encoder_out_lens, y.values, y_lens)

        if self.use_attention_decoder and asr_count:
            attention_decoder_loss = self.attention_decoder.calc_att_loss(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                ys=y.to(device),
                ys_lens=y_lens.to(device),
            )
        else:
            attention_decoder_loss = torch.empty(0)

        losses = (
            simple_loss,
            pruned_loss,
            ctc_loss,
            attention_decoder_loss,
        )

        return losses, asr_count
