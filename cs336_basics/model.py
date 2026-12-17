"""Transformer language model built from scratch (CS336 Assignment 1, §3).

Allowed building blocks: torch.nn.Parameter, nn.Module containers, basic torch
ops, torch.nn.init.trunc_normal_ (explicitly permitted by the handout) and
torch.sigmoid. No nn.Linear / nn.Embedding / F.* are used.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from jaxtyping import Bool, Float, Int
from torch import Tensor

from .nn_utils import silu, softmax


class Linear(nn.Module):
    """Bias-free linear layer y = x W^T, W shaped (d_out, d_in).

    Init: N(0, 2/(d_in+d_out)) truncated at +/-3 sigma (handout §3.3).
    """

    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in, device=device, dtype=dtype))
        sigma = math.sqrt(2.0 / (d_in + d_out))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=sigma, a=-3 * sigma, b=3 * sigma)

    def forward(self, x: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return x @ self.weight.T


class Embedding(nn.Module):
    """Token embedding lookup table, init N(0,1) truncated at +/-3."""

    def __init__(self, vocab_size: int, d_model: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Int[Tensor, " ..."]) -> Float[Tensor, " ... d_model"]:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * gain. Computed in float32."""

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms * self.weight).to(in_dtype)


class RotaryPositionalEmbedding(nn.Module):
    """RoPE (Su et al. 2021). No learnable parameters.

    Rotates consecutive pairs (x[2k], x[2k+1]) by angle
    theta_{i,k} = i / Theta^(2k/d_k). cos/sin tables are precomputed buffers.
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.d_k = d_k
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        # inv_freq[k] = Theta^(-2k/d_k), k = 0 .. d_k/2 - 1
        inv_freq = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
        angles = positions[:, None] * inv_freq[None, :]  # (max_seq_len, d_k/2)
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def forward(
        self,
        x: Float[Tensor, " ... seq d_k"],
        token_positions: Int[Tensor, " ... seq"] | None = None,
    ) -> Float[Tensor, " ... seq d_k"]:
        seq_len = x.shape[-2]
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device)
        cos = self.cos_cached[token_positions]  # (..., seq, d_k/2)
        sin = self.sin_cached[token_positions]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """softmax(Q K^T / sqrt(d_k)) V; mask True = attend, False = -inf."""
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = softmax(scores, dim=-1)
    return attn @ V


class SwiGLU(nn.Module):
    """SwiGLU FFN: W2 (SiLU(W1 x) * W3 x)."""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFeedForward(nn.Module):
    """SiLU-only FFN for the swiglu_ablation: W2 SiLU(W1 x)."""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        return self.w2(silu(self.w1(x)))


class MultiHeadSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional RoPE.

    Q/K/V projections are single (d_model, d_model) matmuls whose rows are the
    per-head matrices concatenated in head order (matches reference state dict).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope = (
            RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)
            if theta is not None and max_seq_len is not None
            else None
        )

    def forward(
        self,
        x: Float[Tensor, " ... seq d_model"],
        token_positions: Int[Tensor, " ... seq"] | None = None,
    ) -> Float[Tensor, " ... seq d_model"]:
        seq_len = x.shape[-2]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Split heads: (..., seq, d_model) -> (..., heads, seq, d_k)
        lead = x.shape[:-2]
        q = q.reshape(*lead, seq_len, self.num_heads, self.d_k).transpose(-3, -2)
        k = k.reshape(*lead, seq_len, self.num_heads, self.d_k).transpose(-3, -2)
        v = v.reshape(*lead, seq_len, self.num_heads, self.d_k).transpose(-3, -2)
        if self.rope is not None:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        # Causal mask: query i may attend to keys j <= i.
        i = torch.arange(seq_len, device=x.device)
        causal_mask = i[:, None] >= i[None, :]
        out = scaled_dot_product_attention(q, k, v, mask=causal_mask)
        # Merge heads back: (..., heads, seq, d_k) -> (..., seq, d_model)
        out = out.transpose(-3, -2).reshape(*lead, seq_len, self.d_model)
        return self.output_proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm (default) or post-norm Transformer block.

    pre:  y = x + MHA(RMSNorm(x)); out = y + FFN(RMSNorm(y))
    post: y = RMSNorm(x + MHA(x)); out = RMSNorm(y + FFN(y))
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float = 10000.0,
        use_rope: bool = True,
        use_norm: bool = True,
        norm_position: str = "pre",
        ffn_type: str = "swiglu",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.use_norm = use_norm
        self.norm_position = norm_position
        self.attn = MultiHeadSelfAttention(
            d_model,
            num_heads,
            max_seq_len=max_seq_len if use_rope else None,
            theta=theta if use_rope else None,
            device=device,
            dtype=dtype,
        )
        if ffn_type == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        elif ffn_type == "silu":
            self.ffn = SiLUFeedForward(d_model, d_ff, device=device, dtype=dtype)
        else:
            raise ValueError(f"Unknown ffn_type {ffn_type}")
        if use_norm:
            self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
            self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[Tensor, " ... seq d_model"],
        token_positions: Int[Tensor, " ... seq"] | None = None,
    ) -> Float[Tensor, " ... seq d_model"]:
        if self.norm_position == "pre":
            h = self.ln1(x) if self.use_norm else x
            y = x + self.attn(h, token_positions)
            h2 = self.ln2(y) if self.use_norm else y
            return y + self.ffn(h2)
        else:  # post-norm
            y = x + self.attn(x, token_positions)
            y = self.ln1(y) if self.use_norm else y
            z = y + self.ffn(y)
            return self.ln2(z) if self.use_norm else z


class TransformerLM(nn.Module):
    """Embedding -> L x TransformerBlock -> final RMSNorm -> LM head."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float = 10000.0,
        use_rope: bool = True,
        use_norm: bool = True,
        norm_position: str = "pre",
        ffn_type: str = "swiglu",
        tie_weights: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.context_length = context_length
        self.tie_weights = tie_weights
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    use_rope=use_rope,
                    use_norm=use_norm,
                    norm_position=norm_position,
                    ffn_type=ffn_type,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.use_norm = use_norm
        if use_norm:
            self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        if tie_weights:
            # Leaderboard modification: share the embedding matrix with the LM
            # head (no separate lm_head parameters). Re-init the shared matrix
            # with a smaller std, as recommended for weight tying.
            self.lm_head = None
            sigma = math.sqrt(2.0 / (d_model + vocab_size))
            nn.init.trunc_normal_(
                self.token_embeddings.weight, mean=0.0, std=sigma, a=-3 * sigma, b=3 * sigma
            )
        else:
            self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(
        self,
        in_indices: Int[Tensor, " ... seq"],
        token_positions: Int[Tensor, " ... seq"] | None = None,
    ) -> Float[Tensor, " ... seq vocab_size"]:
        x = self.token_embeddings(in_indices)
        for layer in self.layers:
            x = layer(x, token_positions)
        if self.use_norm:
            x = self.ln_final(x)
        if self.tie_weights:
            return x @ self.token_embeddings.weight.T
        return self.lm_head(x)