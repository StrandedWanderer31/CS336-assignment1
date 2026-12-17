"""Plot training curves and summarize run results for the report.

Usage:
    python -m cs336_basics.plot_results --runs-dir runs --fig-dir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_log(run_dir: Path) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    log_path = run_dir / "log.jsonl"
    if not log_path.exists():
        return train, val
    with open(log_path) as f:
        for line in f:
            rec = json.loads(line)
            if "train_loss" in rec:
                train.append(rec)
            if "val_loss" in rec:
                val.append(rec)
    return train, val


def plot_run(run_dir: Path, fig_dir: Path) -> dict | None:
    train, val = load_log(run_dir)
    if not train:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["step"] for r in train], [r["train_loss"] for r in train], label="train", alpha=0.6, lw=1)
    if val:
        ax.plot([r["step"] for r in val], [r["val_loss"] for r in val], label="val", lw=2)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(run_dir.name)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{run_dir.name}.png", dpi=130)
    plt.close(fig)
    summary = {
        "run": run_dir.name,
        "final_train_loss": train[-1]["train_loss"],
        "final_val_loss": val[-1]["val_loss"] if val else None,
        "best_val_loss": min(r["val_loss"] for r in val) if val else None,
        "steps": train[-1]["step"] + 1,
        "tokens_seen": train[-1].get("tokens_seen"),
        "wall_time_s": train[-1].get("wall_time_s"),
        "tokens_per_s": train[-1].get("tokens_per_s"),
    }
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        summary["config"] = json.load(open(cfg_path))
    return summary


def plot_comparison(run_dirs: list[Path], fig_dir: Path, name: str, metric: str = "val_loss",
                    x_axis: str = "step", y_log: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for run_dir in run_dirs:
        train, val = load_log(run_dir)
        series = val if metric == "val_loss" else train
        key = "val_loss" if metric == "val_loss" else "train_loss"
        if series:
            if x_axis == "wall":
                xs = [r.get("wall_time_s", 0.0) / 60.0 for r in series]
            elif x_axis == "tokens":
                xs = [r.get("tokens_seen", 0) / 1e6 for r in series]
            else:
                xs = [r["step"] for r in series]
            ax.plot(xs, [r[key] for r in series], label=run_dir.name, lw=1.5)
    if y_log:
        ax.set_yscale("log")
    ax.set_xlabel({"wall": "wall time (min)", "tokens": "tokens seen (M)"}.get(x_axis, "step"))
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(name)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--fig-dir", default="figures")
    args = p.parse_args()
    runs_dir = Path(args.runs_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    run_dirs = sorted(d for d in runs_dir.iterdir()
                      if d.is_dir() and (d / "log.jsonl").exists()
                      and not d.name.startswith("_"))  # exclude memory-limit probes
    for run_dir in run_dirs:
        s = plot_run(run_dir, fig_dir)
        if s:
            summaries.append(s)
            print(json.dumps({k: v for k, v in s.items() if k != "config"}, ensure_ascii=False))

    # Comparison plots for ablations / sweeps when the runs exist.
    groups = {
        "lr_sweep": [d for d in run_dirs if d.name.startswith("lr_")],
        "batch_sweep": [d for d in run_dirs if d.name.startswith("bs_")]
                       + [d for d in run_dirs if d.name == "ts_baseline"],
        "ablations": [d for d in run_dirs if d.name.startswith("abl_")] + [d for d in run_dirs if d.name == "ts_baseline"],
        "owt_leaderboard": [d for d in run_dirs if d.name in ("owt_main", "lb_tied")],
        "ctx_sweep": [d for d in run_dirs if d.name.startswith("ctx_")]
                     + [d for d in run_dirs if d.name == "lr_1e-3"],
    }
    for name, dirs in groups.items():
        if len(dirs) >= 2:
            # Diverged LR runs can reach huge losses; log scale keeps the
            # converged curves readable in the same figure.
            y_log = name == "lr_sweep" and any(
                (load_log(d)[1] and max(r["val_loss"] for r in load_log(d)[1]) > 15)
                for d in dirs)
            plot_comparison(dirs, fig_dir, name, y_log=y_log)
            if name == "owt_leaderboard":
                plot_comparison(dirs, fig_dir, "owt_leaderboard_wall", x_axis="wall")
            if name == "batch_sweep":
                plot_comparison(dirs, fig_dir, "batch_sweep_tokens", x_axis="tokens")

    with open(fig_dir / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()