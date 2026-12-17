"""Text generation with temperature / top-p sampling (CS336 Assignment 1, §6).

CLI:
    python -m cs336_basics.generate --checkpoint runs/ts_baseline/checkpoint_final.pt \
        --vocab runs/tokenizers/ts_vocab.json --merges runs/tokenizers/ts_merges.txt \
        --prompt "Once upon a time" --max-new-tokens 256 --temperature 0.8 --top-p 0.9
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import TransformerLM
from .nn_utils import softmax
from .tokenizer import Tokenizer


@torch.no_grad()
def generate(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    context_length: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token: str | None = "<|endoftext|>",
    device: str = "cpu",
) -> str:
    """Autoregressive decoding; stops at EOS or max_new_tokens."""
    model.eval()
    ids = tokenizer.encode(prompt)
    eos_id = tokenizer.token_to_id.get(eos_token.encode("utf-8")) if eos_token else None
    for _ in range(max_new_tokens):
        context = ids[-context_length:]
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)[0, -1]  # (vocab,)
        if temperature <= 0:
            next_id = int(logits.argmax().item())
        else:
            probs = softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                # Keep the smallest set whose cumulative prob >= top_p:
                # remove tokens whose preceding cumulative mass already >= p.
                to_remove = cumulative - sorted_probs >= top_p
                sorted_probs[to_remove] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum()
                next_id = int(sorted_idx[torch.multinomial(sorted_probs, 1)].item())
            else:
                next_id = int(torch.multinomial(probs, 1).item())
        if eos_id is not None and next_id == eos_id:
            break
        ids.append(next_id)
    return tokenizer.decode(ids)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--merges", required=True)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config")
    if cfg is None:
        # Fall back to config.json next to the checkpoint.
        import json

        cfg = json.load(open(Path(args.checkpoint).parent / "config.json"))
    model = TransformerLM(
        vocab_size=cfg["vocab_size"],
        context_length=cfg["context_length"],
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
        rope_theta=cfg.get("rope_theta", 10000.0),
        use_rope=not cfg.get("no_rope", False),
        use_norm=not cfg.get("no_norm", False),
        norm_position="post" if cfg.get("post_norm", False) else "pre",
        ffn_type=cfg.get("ffn_type", "swiglu"),
        tie_weights=cfg.get("tie_weights", False),
    )
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens=["<|endoftext|>"])

    outputs = []
    for i in range(args.num_samples):
        text = generate(
            model,
            tokenizer,
            args.prompt,
            args.max_new_tokens,
            cfg["context_length"],
            temperature=args.temperature,
            top_p=args.top_p,
            device=args.device,
        )
        outputs.append(f"=== sample {i} (temp={args.temperature}, top_p={args.top_p}) ===\n{text}\n")
    result = "\n".join(outputs)
    print(result)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(result)


if __name__ == "__main__":
    main()