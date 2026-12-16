"""learning_rate_tuning (CS336 Assignment 1 §4.2).

Toy experiment: weights ~ 5*randn(10,10), loss = mean(w^2), SGD with
lr_t = lr / sqrt(t+1) decay, 10 steps, for lr in {1, 10, 100, 1000}.
Records per-step loss and weight norms to JSON for the report.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def run(lr: float, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    weights = torch.nn.Parameter(5.0 * torch.randn(10, 10))
    losses, norms = [], []
    for t in range(10):
        loss = (weights**2).mean()
        losses.append(loss.item())
        norms.append(weights.detach().norm().item())
        loss.backward()
        with torch.no_grad():
            weights -= (lr / math.sqrt(t + 1)) * weights.grad
        weights.grad = None
    losses.append((weights**2).mean().item())
    norms.append(weights.detach().norm().item())
    return {"lr": lr, "losses": losses, "weight_norms": norms}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/lr_toy.json")
    args = p.parse_args()
    results = [run(lr) for lr in [1.0, 10.0, 100.0, 1000.0]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    for r in results:
        print(f"lr={r['lr']:>7}: loss {r['losses'][0]:.3f} -> {r['losses'][-1]:.3e}")


if __name__ == "__main__":
    main()