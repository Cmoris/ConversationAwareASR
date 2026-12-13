"""Sinusoidal absolute position embeddings and adjacent-pair rotary embeddings."""

import math
from typing import Optional

import torch
from torch import Tensor, nn


def _angles(x: Tensor, dim: int, base: float, offset: int, seq_dim: int) -> Tensor:
    """Return broadcastable angles with one frequency per adjacent feature pair."""
    if not x.is_floating_point() or x.ndim < 2:
        raise ValueError("Expected floating-point input with time and feature axes")
    if not -x.ndim <= seq_dim < x.ndim or seq_dim % x.ndim == x.ndim - 1:
        raise ValueError("seq_dim must identify an axis before the feature axis")
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")

    # Compute phases outside half precision, even after model.half().
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    positions = torch.arange(x.size(seq_dim), device=x.device, dtype=dtype) + offset
    pairs = torch.arange(0, dim, 2, device=x.device, dtype=dtype)
    inv_freq = torch.exp(pairs * (-math.log(base) / dim))
    shape = [1] * x.ndim
    shape[seq_dim] = x.size(seq_dim)
    return positions.view(shape) * inv_freq


class RotaryPositionalEmbedding(nn.Module):
    """Rotate query/key pairs before attention. Leave values unchanged.

    Accepts split heads [B,H,T,Dh] or packed projections [B,T,d_model].
    For [T,B,H,Dh] use seq_dim=0. d_model is the total projected Q/K width.
    With a KV cache, rotate only new keys and queries at their absolute offset.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        partial_rotary_factor: float = 1.0,
        base: float = 10000.0,
        *,
        seq_dim: int = -2,
    ):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if not 0 < partial_rotary_factor <= 1:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        if not math.isfinite(base) or base <= 0:
            raise ValueError("base must be finite and positive")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rotary_dim = int(self.head_dim * partial_rotary_factor) // 2 * 2
        if self.rotary_dim < 2:
            raise ValueError("Each head must have at least one rotary pair")
        self.base = base
        self.seq_dim = seq_dim

    def _rotate(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        packed = x.size(-1) == self.d_model and self.num_heads > 1
        if packed:
            x = x.unflatten(-1, (self.num_heads, self.head_dim))
            cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        elif x.size(-1) != self.head_dim:
            raise ValueError("Last dimension must equal head_dim or d_model")
        prefix = x[..., :self.rotary_dim]
        even, odd = prefix[..., 0::2], prefix[..., 1::2]
        rotated = torch.stack(
            (even * cos - odd * sin, even * sin + odd * cos), dim=-1
        ).flatten(-2).to(x.dtype)
        if self.rotary_dim < self.head_dim:
            rotated = torch.cat((rotated, x[..., self.rotary_dim:]), dim=-1)
        return rotated.flatten(-2) if packed else rotated

    def forward(
        self, q: Tensor, k: Optional[Tensor] = None, *, offset: int = 0,
        key_offset: Optional[int] = None,
    ):
        """Return rotated q, or (q, k). key_offset defaults to offset."""
        angles = _angles(q, self.rotary_dim, self.base, offset, self.seq_dim)
        cos, sin = angles.cos(), angles.sin()
        query = self._rotate(q, cos, sin)
        if k is None:
            return query
        if k.ndim != q.ndim or k.device != q.device or k.dtype != q.dtype:
            raise ValueError("Query and key must share rank, device and dtype")
        if key_offset is None:
            key_offset = offset
        if key_offset != offset or k.size(self.seq_dim) != q.size(self.seq_dim):
            angles = _angles(k, self.rotary_dim, self.base, key_offset, self.seq_dim)
            cos, sin = angles.cos(), angles.sin()
        return query, self._rotate(k, cos, sin)


class AbsolutePositionalEmbedding(nn.Module):
    """Add fixed sine/cosine positions to [B,T,D] or [T,B,D] with seq_dim=0."""

    def __init__(self, d_model: int, base: float = 10000.0, *, seq_dim: int = -2):
        super().__init__()
        if d_model <= 0 or not math.isfinite(base) or base <= 0:
            raise ValueError("d_model and base must be positive and finite")
        self.d_model = d_model
        self.base = base
        self.seq_dim = seq_dim

    def forward(self, x: Tensor, *, offset: int = 0) -> Tensor:
        """Add positions starting at offset, measured in encoder frames."""
        if x.ndim < 2 or x.size(-1) != self.d_model:
            raise ValueError("Last dimension must equal d_model")
        angles = _angles(x, self.d_model, self.base, offset, self.seq_dim)
        pe = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return (x + pe[..., :self.d_model]).to(x.dtype)


# Preserve the original spelling for existing imports.
RotaryPostionalEmbedding = RotaryPositionalEmbedding
