"""Resource accounting for transformer_accounting and adamw_accounting problems.

Pure arithmetic (no torch needed). Run:
    python -m cs336_basics.resource_accounting
Outputs JSON to runs/resource_accounting.json and prints a human-readable summary.
"""

from __future__ import annotations

import json
import math
import os


def round64(x: float) -> int:
    return int(round(x / 64)) * 64


def model_params(vocab: int, d: int, L: int, d_ff: int) -> dict:
    emb = vocab * d
    head = vocab * d
    ln_final = d
    attn = 4 * d * d
    ffn = 3 * d * d_ff
    norms = 2 * d
    per_layer = attn + ffn + norms
    total = emb + head + ln_final + L * per_layer
    return {
        "token_embeddings": emb,
        "lm_head": head,
        "ln_final": ln_final,
        "per_layer_attn": attn,
        "per_layer_ffn": ffn,
        "per_layer_norms": norms,
        "per_layer_total": per_layer,
        "all_layers": L * per_layer,
        "total": total,
        "fp32_bytes": 4 * total,
        "fp32_GiB": 4 * total / 2**30,
        "fp32_GB": 4 * total / 1e9,
    }


def forward_flops(vocab: int, s: int, d: int, L: int, h: int, d_ff: int, B: int = 1) -> dict:
    # per layer (batch B, seq s)
    qkv = 3 * 2 * B * s * d * d          # Q,K,V projections
    qk = 2 * B * s * s * d               # QK^T across heads (h * 2*B*s*s*d_h)
    av = 2 * B * s * s * d               # softmax(scores) @ V
    out_proj = 2 * B * s * d * d
    ffn = 3 * 2 * B * s * d * d_ff       # W1, W3, W2
    per_layer = qkv + qk + av + out_proj + ffn
    lm_head = 2 * B * s * d * vocab
    total = L * per_layer + lm_head
    return {
        "per_layer": {
            "qkv_proj": qkv,
            "qk_transpose": qk,
            "attn_times_v": av,
            "output_proj": out_proj,
            "ffn_swiglu": ffn,
            "total": per_layer,
        },
        "all_layers_total": L * per_layer,
        "lm_head": lm_head,
        "total": total,
        "fractions": {
            "qkv_proj": L * qkv / total,
            "qk_transpose": L * qk / total,
            "attn_times_v": L * av / total,
            "output_proj": L * out_proj / total,
            "ffn_swiglu": L * ffn / total,
            "lm_head": lm_head / total,
            "attention_total": L * (qkv + qk + av + out_proj) / total,
        },
    }


def adamw_memory(vocab: int, s: int, d: int, L: int, h: int, d_ff: int) -> dict:
    """fp32 peak memory = params + grads + optimizer(m,v) + activations."""
    P = model_params(vocab, d, L, d_ff)["total"]
    # activations per batch item (element counts), per the problem's list:
    # per layer: 2 RMSNorm outputs (2*s*d), QKV (3*s*d), QK^T (h*s^2),
    # softmax (h*s^2), weighted V (s*d), output proj (s*d),
    # SwiGLU: W1 (s*d_ff), SiLU (s*d_ff), elementwise product (s*d_ff),
    #         W3 (s*d_ff), W2 output (s*d)
    per_layer = 8 * s * d + 2 * h * s * s + 4 * s * d_ff
    act_per_batch = L * per_layer + s * d + 2 * s * vocab  # final norm + logits + CE softmax
    return {
        "P": P,
        "params_bytes": 4 * P,
        "grads_bytes": 4 * P,
        "optimizer_bytes": 8 * P,
        "static_bytes": 16 * P,
        "activations_elements_per_batch": act_per_batch,
        "activations_bytes_per_batch": 4 * act_per_batch,
        "a_GB": 4 * act_per_batch / 1e9,
        "b_GB": 16 * P / 1e9,
        "max_batch_80GB_decimal": math.floor((80e9 - 16 * P) / (4 * act_per_batch)),
        "max_batch_80GiB": math.floor((80 * 2**30 - 16 * P) / (4 * act_per_batch)),
    }


def main() -> None:
    V, s, d, L, h = 50257, 1024, 1600, 48, 25
    d_ff = 4288
    out: dict = {}

    out["gpt2_xl_params"] = model_params(V, d, L, d_ff)
    out["gpt2_xl_forward_flops_ctx1024"] = forward_flops(V, s, d, L, h, d_ff)
    out["gpt2_xl_forward_flops_ctx16384"] = forward_flops(V, 16384, d, L, h, d_ff)

    sizes = {
        "small": dict(L=12, d=768, h=12),
        "medium": dict(L=24, d=1024, h=16),
        "large": dict(L=36, d=1280, h=20),
        "xl": dict(L=48, d=1600, h=25),
    }
    out["size_breakdown"] = {}
    for name, cfg in sizes.items():
        dd = cfg["d"]
        ff = round64(8 / 3 * dd)
        out["size_breakdown"][name] = {
            "config": {**cfg, "d_ff": ff, "vocab": V, "ctx": s},
            "params": model_params(V, dd, cfg["L"], ff),
            "flops": forward_flops(V, s, dd, cfg["L"], cfg["h"], ff),
        }

    mem = adamw_memory(V, s, d, L, h, d_ff)
    out["adamw_memory_xl"] = mem

    # (c) one AdamW step: ~10 elementwise FLOPs per parameter
    # weight decay: 2 (mul, sub); m update: 2; v update: 3 (mul, mul, add);
    # bias-corrected step: sqrt(1), div(1), mul(1)... counted as ~10P total.
    P = mem["P"]
    out["adamw_step_flops"] = {"expression": "~10P", "value_10P": 10 * P}

    # (d) H100 training time
    fwd = out["gpt2_xl_forward_flops_ctx1024"]["total"]  # B=1
    step_flops = 3 * fwd * 1024  # fwd + 2*fwd backward, batch 1024
    total_flops = step_flops * 400_000
    peak = 495e12 * 0.5
    seconds = total_flops / peak
    out["h100_training"] = {
        "forward_flops_per_seq_B1": fwd,
        "flops_per_step_batch1024": step_flops,
        "total_flops_400k_steps": total_flops,
        "effective_flops_per_s": peak,
        "seconds": seconds,
        "hours": seconds / 3600,
        "days": seconds / 86400,
    }

    os.makedirs("runs", exist_ok=True)
    with open("runs/resource_accounting.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
