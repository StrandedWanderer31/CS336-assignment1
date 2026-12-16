"""Numerical utilities implemented from scratch (CS336 Assignment 1).

Only torch elementwise/reduction primitives are used; no torch.nn.functional.
"""

from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor


def softmax(x: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """Numerically stable softmax along `dim` (max-subtraction trick)."""
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def silu(x: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """SiLU / swish activation: x * sigmoid(x)."""
    return x * torch.sigmoid(x)


def cross_entropy(
    inputs: Float[Tensor, " ... vocab_size"],
    targets: Int[Tensor, " ..."],
) -> Float[Tensor, ""]:
    """Mean cross-entropy over all leading dimensions.

    Uses the log-sum-exp form so that log(exp(...)) cancels analytically:
        loss_i = logsumexp(logits_i) - logits_i[target_i]
    which is stable even for very large logits.
    """
    vocab_dim = inputs.dim() - 1
    x_max = inputs.max(dim=vocab_dim, keepdim=True).values
    shifted = inputs - x_max
    log_sum_exp = x_max.squeeze(vocab_dim) + torch.log(torch.exp(shifted).sum(dim=vocab_dim))
    target_logits = inputs.gather(vocab_dim, targets.unsqueeze(vocab_dim)).squeeze(vocab_dim)
    return (log_sum_exp - target_logits).mean()