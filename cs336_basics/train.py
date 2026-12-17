"""Training loop (CS336 Assignment 1, §5.3 training_together).

CLI-configurable training with memmap data loading, cosine LR schedule with
warmup, gradient clipping, periodic checkpointing and train/val loss logging
(step + wall-clock time) to a JSONL file. wandb is optional (--wandb).

Example:
    python -m cs336_basics.train --train-data data/ts_train_ids.npy \
        --val-data data/ts_valid_ids.npy --out-dir runs/ts_baseline \
        --vocab-size 10000 --d-model 512 --num-layers 4 --num-heads 16 \
        --d-ff 1344 --context-length 256 --batch-size 64 --total-tokens 327680000 \
        --max-lr 6e-4 --min-lr 6e-5 --warmup-iters 200 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import save_checkpoint
from .data import get_batch
from .model import TransformerLM
from .nn_utils import cross_entropy
from .optim import AdamW
from .schedule import get_lr_cosine_schedule, gradient_clipping


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CS336 Assignment 1 training loop")
    p.add_argument("--train-data", required=True, help="Path to tokenized training .npy (uint16)")
    p.add_argument("--val-data", default=None, help="Path to tokenized validation .npy")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    # model
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--no-rope", action="store_true", help="NoPE ablation")
    p.add_argument("--no-norm", action="store_true", help="Remove all RMSNorms (ablation)")
    p.add_argument("--post-norm", action="store_true", help="Post-norm ablation")
    p.add_argument("--ffn-type", choices=["swiglu", "silu"], default="swiglu")
    p.add_argument("--tie-weights", action="store_true", help="Tie embedding and LM head (leaderboard modification)")
    # optimization
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1,
                   help="Micro-batches per optimizer step (effective batch = batch_size*grad_accum)")
    p.add_argument("--total-tokens", type=int, default=327_680_000)
    p.add_argument("--max-steps", type=int, default=None, help="Override step count (default: total_tokens/(batch*ctx))")
    p.add_argument("--max-lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-iters", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    # logging / eval
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--keep-last-checkpoint", action="store_true", help="Only keep checkpoint_latest.pt")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, val_data, batch_size, context_length, device, num_batches) -> float:
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = get_batch(val_data, batch_size, context_length, device)
        logits = model(x)
        losses.append(cross_entropy(logits, y).item())
    model.train()
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data = np.load(args.train_data, mmap_mode="r")
    val_data = np.load(args.val_data, mmap_mode="r") if args.val_data else None

    tokens_per_step = args.batch_size * args.grad_accum * args.context_length
    steps = args.max_steps or math.ceil(args.total_tokens / tokens_per_step)
    device = args.device
    if str(device).startswith("cuda"):
        # TF32 tensor-core matmuls on CUDA (handout-recommended speedup).
        torch.set_float32_matmul_precision("high")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        use_rope=not args.no_rope,
        use_norm=not args.no_norm,
        norm_position="post" if args.post_norm else "pre",
        ffn_type=args.ffn_type,
        tie_weights=args.tie_weights,
        device=device,
    )
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    start_step = 0
    wall_offset = 0.0
    resume_path = args.resume
    if resume_path is None and not (out_dir / "checkpoint_final.pt").exists():
        latest = out_dir / "checkpoint_latest.pt"
        if latest.exists():
            resume_path = str(latest)
        else:
            numbered = sorted(out_dir.glob("checkpoint_[0-9]*.pt"),
                              key=lambda p: int(p.stem.split("_")[1]))
            if numbered:
                resume_path = str(numbered[-1])
    if resume_path:
        from .checkpoint import load_checkpoint

        start_step = load_checkpoint(resume_path, model, optimizer)
        print(f"Resumed from {resume_path} at step {start_step}")
        # Drop stale log records at/after the checkpoint so curves stay monotonic.
        log_path = out_dir / "log.jsonl"
        if log_path.exists():
            kept = [l for l in log_path.read_text(encoding="utf-8").splitlines()
                    if l.strip() and json.loads(l).get("step", -1) < start_step]
            log_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            wall_offset = max((json.loads(l).get("wall_time_s", 0.0) for l in kept), default=0.0)

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(project="cs336-assignment1", name=args.run_name or out_dir.name, config=vars(args))

    config = vars(args) | {"num_parameters": n_params, "total_steps": steps}
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    log_path = out_dir / "log.jsonl"
    log_f = open(log_path, "a")

    print(f"Model parameters: {n_params:,}; steps: {steps}; tokens/step: {tokens_per_step}")
    t_start = time.time()
    tokens_seen = start_step * tokens_per_step
    model.train()
    for step in range(start_step, steps):
        lr = get_lr_cosine_schedule(step, args.max_lr, args.min_lr, args.warmup_iters, steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.context_length, device)
            logits = model(x)
            loss = cross_entropy(logits, y)
            (loss / args.grad_accum).backward()
            loss_sum += loss.item()
        loss_value = loss_sum / args.grad_accum
        gradient_clipping(model.parameters(), args.grad_clip)
        optimizer.step()
        tokens_seen += tokens_per_step

        if step % args.log_every == 0 or step == steps - 1:
            wall = time.time() - t_start + wall_offset
            record = {
                "step": step,
                "train_loss": loss_value,
                "lr": lr,
                "tokens_seen": tokens_seen,
                "wall_time_s": wall,
                "tokens_per_s": tokens_seen / max(wall, 1e-9),
            }
            log_f.write(json.dumps(record) + "\n")
            log_f.flush()
            if wandb_run:
                wandb_run.log(record, step=step)
            if step % (args.log_every * 10) == 0 or step == steps - 1:
                print(
                    f"step {step}/{steps} loss {loss_value:.4f} lr {lr:.2e} "
                    f"tok/s {record['tokens_per_s']:.0f} wall {wall:.0f}s",
                    flush=True,
                )

        if val_data is not None and (step % args.eval_every == 0 or step == steps - 1):
            val_loss = evaluate(model, val_data, args.batch_size, args.context_length, device, args.eval_batches)
            record = {"step": step, "val_loss": val_loss, "wall_time_s": time.time() - t_start + wall_offset}
            log_f.write(json.dumps(record) + "\n")
            log_f.flush()
            if wandb_run:
                wandb_run.log(record, step=step)
            print(f"step {step} val_loss {val_loss:.4f}", flush=True)

        if step % args.checkpoint_every == 0 and step > start_step:
            if args.keep_last_checkpoint:
                save_checkpoint(model, optimizer, step, out_dir / "checkpoint_latest.pt")
            else:
                save_checkpoint(model, optimizer, step, out_dir / f"checkpoint_{step}.pt")

    save_checkpoint(model, optimizer, steps, out_dir / "checkpoint_final.pt")
    # Embed the config in the final checkpoint so generate.py can rebuild the model.
    final_ckpt = torch.load(out_dir / "checkpoint_final.pt", map_location="cpu", weights_only=False)
    final_ckpt["config"] = config
    torch.save(final_ckpt, out_dir / "checkpoint_final.pt")
    log_f.close()
    if wandb_run:
        wandb_run.finish()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        print(f"cuda_max_memory_allocated_mb {torch.cuda.max_memory_allocated() / 2**20:.1f}", flush=True)
    print(f"Done. Total wall time: {time.time() - t_start + wall_offset:.0f}s. Outputs in {out_dir}")


if __name__ == "__main__":
    main()