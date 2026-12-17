"""Orchestrate all CS336 assignment-1 experiments (real runs, resumable stages).

Stages:
  test      - full pytest suite (output saved to runs/pytest_output.txt)
  bpe       - train TS(10k)/OWT(32k) tokenizers + full-corpus uint16 encoding
  tokexpt   - tokenizer compression/throughput cross experiments + toy LR
  lrsweep   - short LR sweep on TinyStories (3e-4 / 6e-4 / 1e-3 / 3e-3 diverge)
  baseline  - full 327.68M-token TinyStories run with best LR
  batch     - batch-size sweep (16/32/128) at fixed token budget
  ablations - no-norm / post-norm / NoPE / SiLU-FFN (40.96M tokens each)
  owt       - OWT main experiment (same arch/steps as TS baseline)
  generate  - text samples from TS baseline and OWT checkpoints
  plots     - curves + summary.json

Usage:
    python -m cs336_basics.run_experiments --stages test,bpe,tokexpt,lrsweep
    python -m cs336_basics.run_experiments --stages baseline,batch,ablations,owt,generate,plots
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
DATA = REPO.parent / "data"
RUNS = REPO / "runs"

COMMON = [
    "--train-data", str(DATA / "ts_train_ids.npy"),
    "--val-data", str(DATA / "ts_valid_ids.npy"),
    "--vocab-size", "10000", "--d-model", "512", "--num-layers", "4",
    "--num-heads", "16", "--d-ff", "1344", "--context-length", "256",
    "--device", "cuda", "--seed", "42",
    "--eval-every", "100", "--eval-batches", "10", "--log-every", "20",
    "--keep-last-checkpoint",
]


def run(cmd: list[str], log_name: str | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    if log_name:
        with open(RUNS / log_name, "w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        tail = (RUNS / log_name).read_text(encoding="utf-8", errors="replace")[-2000:]
        print(tail, flush=True)
    else:
        proc = subprocess.run(cmd, cwd=REPO)
    if proc.returncode != 0:
        raise SystemExit(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def train_args(out_name: str, extra: list[str]) -> list[str]:
    return [PY, "-m", "cs336_basics.train", "--out-dir", str(RUNS / out_name), *COMMON, *extra]


def stage_test() -> None:
    run([PY, "-m", "pytest", "tests", "-v", "--timeout=1200"], "pytest_output.txt")


def ensure_plain_corpora() -> None:
    """Decompress OWT .gz corpora once; all stages use the plain-text copies."""
    import gzip
    import shutil

    for name in ["owt_train.txt", "owt_valid.txt"]:
        gz = DATA / (name + ".gz")
        plain = DATA / name
        if plain.exists() and plain.stat().st_size > 0:
            continue
        if not gz.exists():
            continue
        tmp = plain.with_suffix(".part")
        print(f"decompressing {gz.name} -> {plain.name}", flush=True)
        with gzip.open(gz, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=64 * 1024 * 1024)
        tmp.replace(plain)


def stage_bpe() -> None:
    ensure_plain_corpora()
    for corpus in ["ts", "owt"]:
        stats = RUNS / "tokenizers" / f"{corpus}_stats.json"
        ids = DATA / f"{corpus}_train_ids.npy"
        if stats.exists() and ids.exists():
            print(f"skip {corpus} (already done)")
            continue
        run([PY, "-m", "cs336_basics.train_bpe_script", "--corpus", corpus,
             "--data-dir", str(DATA), "--out-dir", str(RUNS / "tokenizers")],
            f"bpe_{corpus}.log")


def stage_tokexpt() -> None:
    run([PY, "-m", "cs336_basics.tokenizer_experiments", "--data-dir", str(DATA),
         "--tokenizer-dir", str(RUNS / "tokenizers")], "tokenizer_experiments.log")
    run([PY, "-m", "cs336_basics.lr_toy_experiment"], "lr_toy.log")


def stage_lrsweep() -> None:
    # 3e-4..3e-3 all converged in the short sweep; extend upward to bracket the
    # edge of stability (handout requires at least one divergent run).
    for lr in ["3e-4", "6e-4", "1e-3", "3e-3", "6e-3", "1e-2", "3e-2", "1e-1", "3e-1"]:
        name = f"lr_{lr}"
        if (RUNS / name / "checkpoint_final.pt").exists():
            continue
        run(train_args(name, ["--batch-size", "32", "--max-steps", "1500",
                              "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                              "--warmup-iters", "100", "--checkpoint-every", "250"]),
            f"{name}.log")


def pick_best_lr() -> str:
    best, best_loss = "6e-4", float("inf")
    for lr in ["3e-4", "6e-4", "1e-3"]:
        log = RUNS / f"lr_{lr}" / "log.jsonl"
        if not log.exists():
            continue
        vals = [json.loads(l)["val_loss"] for l in log.read_text().splitlines() if "val_loss" in l]
        if vals and min(vals) < best_loss:
            best, best_loss = lr, min(vals)
    return best


def stage_baseline() -> None:
    if (RUNS / "ts_baseline" / "checkpoint_final.pt").exists():
        print("skip baseline (already done)")
        return
    lr = pick_best_lr()
    print(f"baseline max_lr = {lr}")
    run(train_args("ts_baseline", ["--batch-size", "64", "--total-tokens", "327680000",
                                   "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                                   "--warmup-iters", "200", "--checkpoint-every", "500"]),
        "ts_baseline.log")


def stage_batch() -> None:
    lr = pick_best_lr()
    # bs=128 OOMs on this 12GB GPU (verified: CUDA OOM in backward at step 0,
    # see runs/bs_128.log); it is recorded via the memory-limit probe below.
    for bs in [16, 32]:
        name = f"bs_{bs}"
        if (RUNS / name / "checkpoint_final.pt").exists():
            continue
        run(train_args(name, ["--batch-size", str(bs), "--max-steps", "2500",
                              "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                              "--warmup-iters", "100", "--checkpoint-every", "250"]),
            f"{name}.log")
    # Handout asks to vary batch size "all the way from 1 to the GPU memory
    # limit": add a bs=1 short run and probe the largest batch that fits.
    if not (RUNS / "bs_1" / "checkpoint_final.pt").exists():
        run(train_args("bs_1", ["--batch-size", "1", "--max-steps", "1500",
                                "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                                "--warmup-iters", "100", "--checkpoint-every", "500"]),
            "bs_1.log")
    probe = RUNS / "batch_limit_probe.json"
    results = json.loads(probe.read_text(encoding="utf-8")) if probe.exists() else []
    tried = {r["batch_size"] for r in results}
    for bs in [128, 256, 512, 1024]:
        if bs in tried:
            continue
        name = f"_probe_bs{bs}"
        cmd = train_args(name, ["--batch-size", str(bs), "--max-steps", "30",
                                "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                                "--warmup-iters", "10", "--eval-every", "1000",
                                "--checkpoint-every", "100000"])
        print(f"\n>>> probe bs={bs}", flush=True)
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        ok = proc.returncode == 0
        peak = None
        for line in (proc.stdout + proc.stderr).splitlines():
            if "cuda_max_memory_allocated_mb" in line:
                peak = line
        results.append({"batch_size": bs, "ok": ok, "peak": peak,
                        "tail": (proc.stdout + proc.stderr)[-400:]})
        probe.write_text(json.dumps(results, indent=2), encoding="utf-8")
        if not ok:
            break


def stage_ctxsweep() -> None:
    """Handout §7.2.1 suggests varying context length: short runs at ctx 128/512
    vs the default 256 (same lr/budget as the LR sweep) to compare per-iteration
    runtime and final loss."""
    lr = pick_best_lr()
    for ctx in [128, 512]:
        name = f"ctx_{ctx}"
        if (RUNS / name / "checkpoint_final.pt").exists():
            continue
        args = train_args(name, ["--batch-size", "32", "--max-steps", "1500",
                                 "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                                 "--warmup-iters", "100", "--checkpoint-every", "500"])
        args[args.index("--context-length") + 1] = str(ctx)
        run(args, f"{name}.log")


def stage_ablations() -> None:
    lr = pick_best_lr()
    low_lr = str(float(lr) / 3)
    configs = {
        "abl_no_norm": (["--no-norm"], lr),
        "abl_no_norm_lowlr": (["--no-norm"], low_lr),
        "abl_post_norm": (["--post-norm"], lr),
        "abl_nope": (["--no-rope"], lr),
        "abl_silu": (["--ffn-type", "silu", "--d-ff", "2048"], lr),
    }
    for name, (extra, use_lr) in configs.items():
        if (RUNS / name / "checkpoint_final.pt").exists():
            continue
        args = ["--batch-size", "32", "--max-steps", "5000",
                "--max-lr", use_lr, "--min-lr", str(float(use_lr) / 10),
                "--warmup-iters", "200", "--checkpoint-every", "250", *extra]
        run(train_args(name, args), f"{name}.log")


def stage_owt() -> None:
    if (RUNS / "owt_main" / "checkpoint_final.pt").exists():
        print("skip owt (already done)")
        return
    lr = pick_best_lr()
    # vocab 32000 doubles the logits activations vs TinyStories: micro-batch 64
    # OOMs on this 12GB GPU (bs=32 peaks at ~7.1GB). Use grad accumulation to
    # keep the same effective batch (64) and token budget as the TS baseline.
    args = train_args("owt_main", ["--batch-size", "32", "--grad-accum", "2",
                                   "--total-tokens", "327680000",
                                   "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                                   "--warmup-iters", "200", "--checkpoint-every", "500"])
    args[args.index("--train-data") + 1] = str(DATA / "owt_train_ids.npy")
    args[args.index("--val-data") + 1] = str(DATA / "owt_valid_ids.npy")
    args[args.index("--vocab-size") + 1] = "32000"
    run(args, "owt_main.log")


def stage_generate() -> None:
    out_dir = RUNS / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_sets = {
        "ts": ["Once upon a time", "One day, a little girl named Lily", "The sun was shining and"],
        "owt": ["The future of artificial intelligence", "In a recent study, researchers found that",
                "The president said in a statement that"],
    }
    for ckpt_name, vocab, merges, tag in [
        ("ts_baseline", "ts_vocab.json", "ts_merges.txt", "ts"),
        ("owt_main", "owt_vocab.json", "owt_merges.txt", "owt"),
    ]:
        ckpt = RUNS / ckpt_name / "checkpoint_final.pt"
        if not ckpt.exists():
            continue
        for i, prompt in enumerate(prompt_sets[tag]):
            for temp, top_p in [(0.8, 0.9), (1.0, 1.0), (0.5, 0.95)]:
                out = out_dir / f"{tag}_p{i}_t{temp}_p{top_p}.txt"
                if out.exists():
                    continue
                run([PY, "-m", "cs336_basics.generate", "--checkpoint", str(ckpt),
                     "--vocab", str(RUNS / "tokenizers" / vocab),
                     "--merges", str(RUNS / "tokenizers" / merges),
                     "--prompt", prompt, "--max-new-tokens", "300",
                     "--temperature", str(temp), "--top-p", str(top_p),
                     "--num-samples", "1", "--out", str(out)])


def stage_leaderboard() -> None:
    """Own modification: tie embedding/LM-head weights (fewer params, faster
    steps) and train on OWT with the same 327.68M-token budget as owt_main."""
    if (RUNS / "lb_tied" / "checkpoint_final.pt").exists():
        print("skip leaderboard (already done)")
        return
    lr = pick_best_lr()
    args = train_args("lb_tied", ["--batch-size", "32", "--grad-accum", "2",
                                   "--total-tokens", "327680000",
                                   "--max-lr", lr, "--min-lr", str(float(lr) / 10),
                                   "--warmup-iters", "200", "--checkpoint-every", "500",
                                   "--tie-weights"])
    args[args.index("--train-data") + 1] = str(DATA / "owt_train_ids.npy")
    args[args.index("--val-data") + 1] = str(DATA / "owt_valid_ids.npy")
    args[args.index("--vocab-size") + 1] = "32000"
    run(args, "lb_tied.log")
    out = RUNS / "samples" / "lb_p0_t0.8_p0.9.txt"
    if not out.exists():
        run([PY, "-m", "cs336_basics.generate",
             "--checkpoint", str(RUNS / "lb_tied" / "checkpoint_final.pt"),
             "--vocab", str(RUNS / "tokenizers" / "owt_vocab.json"),
             "--merges", str(RUNS / "tokenizers" / "owt_merges.txt"),
             "--prompt", "The future of artificial intelligence",
             "--max-new-tokens", "300", "--temperature", "0.8", "--top-p", "0.9",
             "--num-samples", "1", "--out", str(out)])


def stage_plots() -> None:
    run([PY, "-m", "cs336_basics.plot_results", "--runs-dir", str(RUNS),
         "--fig-dir", str(REPO / "figures")], "plots.log")


STAGES = {
    "test": stage_test, "bpe": stage_bpe, "tokexpt": stage_tokexpt,
    "lrsweep": stage_lrsweep, "baseline": stage_baseline, "batch": stage_batch,
    "ctxsweep": stage_ctxsweep,
    "ablations": stage_ablations, "owt": stage_owt, "leaderboard": stage_leaderboard,
    "generate": stage_generate, "plots": stage_plots,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stages", default="test,bpe,tokexpt,lrsweep")
    args = p.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    for name in args.stages.split(","):
        name = name.strip()
        print(f"\n===== STAGE {name} =====", flush=True)
        STAGES[name]()
    print("\nAll requested stages finished.", flush=True)


if __name__ == "__main__":
    main()
