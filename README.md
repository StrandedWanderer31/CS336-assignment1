# CS336 Spring 2025 Assignment 1: Basics

For a full description of the assignment, see the assignment handout at
[cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv#installation) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


```sh
uv run pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Download data
Download the TinyStories data and a subsample of OpenWebText

``` sh
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

---

## Implementation notes (this submission)

This repo contains a completed implementation of Assignment 1. All algorithms are
written from scratch under the handout's constraints (only `nn.Parameter`, `nn`
container classes, `optim.Optimizer` base class, `trunc_normal_` and basic torch
ops; no `nn.Linear`/`nn.Embedding`/`F.*`/fused attention/built-in AdamW).

### New files (`cs336_basics/`)

| File | Contents | Handout problem(s) |
|---|---|---|
| `bpe.py` | Byte-level BPE training: GPT-2 pre-tokenization regex, special-token hard boundaries, incremental pair-count index, lexicographic tie-breaking, multiprocessing chunked pre-tokenization | `train_bpe` |
| `tokenizer.py` | `Tokenizer` class: `encode`, streaming `encode_iterable` (constant memory; holds back partial special tokens and the last pre-token across chunk boundaries), `decode`, `from_files` | `tokenizer` |
| `nn_utils.py` | Numerically stable `softmax`, `silu`, `cross_entropy` (logsumexp form) | `softmax`, `positionwise_feedforward`, `cross_entropy` |
| `model.py` | `Linear`, `Embedding`, `RMSNorm`, `RotaryPositionalEmbedding`, `scaled_dot_product_attention`, `SwiGLU`, causal `MultiHeadSelfAttention`, `TransformerBlock` (pre/post-norm), `TransformerLM`; ablation switches (`use_rope`/`use_norm`/`norm_position`/`ffn_type`) and `tie_weights` (embedding/LM-head weight tying, the §7.5 leaderboard modification) | all §3 code problems, leaderboard |
| `optim.py` | `AdamW(Optimizer)` with decoupled weight decay | `adamw` |
| `schedule.py` | Cosine LR schedule with warmup; global L2 gradient clipping | `learning_rate_schedule`, `gradient_clipping` |
| `data.py` | `get_batch` random-offset sampling (memmap friendly); uses int64 start offsets when the corpus exceeds 2^31 tokens (OWT train has 2.73B) | `data_loading` |
| `checkpoint.py` | `save_checkpoint` / `load_checkpoint` | `checkpointing` |
| `train.py` | CLI training loop: memmap uint16 data, jsonl logging, periodic validation/checkpointing, `--resume` + automatic resume from the latest checkpoint, `--grad-accum` (micro-batch gradient accumulation; keeps effective batch 64 for OWT on a 12GB GPU), TF32 on CUDA, optional `--wandb`, ablation flags; logs peak GPU memory at exit | `training_together`, `experiment_log` |
| `generate.py` | Temperature + top-p sampling generation with EOS stop | `decoding`, `generate` |
| `train_bpe_script.py` | BPE training timing/memory/longest-token stats, compression ratios, throughput, full-corpus encoding to uint16 `.npy` | `train_bpe_tinystories`, `train_bpe_expts_owt` |
| `tokenizer_experiments.py` | Cross-corpus compression/throughput experiments | `tokenizer_experiments` |
| `lr_toy_experiment.py` | Toy SGD learning-rate sweep | `learning_rate_tuning` |
| `resource_accounting.py` | Exact parameter/FLOPs/memory/training-time accounting | `transformer_accounting`, `adamw_accounting` |
| `plot_results.py` | Training-curve plots and summary tables from `runs/*/log.jsonl` | `experiment_log` |
| `run_experiments.py` | Resumable experiment orchestration (tests → BPE → sweeps → baseline → ablations → OWT → leaderboard (weight tying) → generation → plots) | §7 experiments |

### Modified original files

- `tests/adapters.py` — rewritten as pure glue connecting all 21 `run_*`/`get_*`
  test interfaces to the implementations above (no substantive logic).
- `tests/test_tokenizer.py` — minimal Windows compatibility shim only: guarded
  `import resource` (Unix-only) and made the memory-limit wrapper a pass-through
  when unavailable. **No assertions changed.**
- `cs336_basics/pretokenization_example.py` — wrapped the trailing demo code in
  `if __name__ == "__main__":` so the module can be imported safely;
  `find_chunk_boundaries` is reused unchanged.
- `README.md` — this section.

### Running without uv (Windows)

```sh
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
.venv/Scripts/python -m pip install -e . pytest pytest-timeout psutil regex matplotlib tiktoken
# Windows: force UTF-8 so fixtures are read with the same encoding as on Linux
set PYTHONUTF8=1
.venv/Scripts/python -m pytest tests/ -v --timeout=1200
# Corpora (TinyStoriesV2-GPT4 train/valid, owt-sample train/valid) go in ../data;
# .gz corpora are decompressed automatically on first use.
.venv/Scripts/python -m cs336_basics.run_experiments --stages test,bpe,tokexpt,lrsweep,baseline,batch,ctxsweep,ablations,owt,leaderboard,generate,plots
```

Experiment artifacts are written under `runs/`. Small result files (tokenizer
vocab/merges/stats, `pytest_output.txt`, experiment JSONs such as
`resource_accounting.json`/`tokenizer_experiments.json`/`lr_toy.json`/
`batch_limit_probe.json`, generated samples) are committed. Per-run training
logs (`runs/*/log.jsonl`) and per-run `config.json` files are committed as
small evidence files; model checkpoints (`*.pt`) and encoded corpora
(`*.npy`) are git-ignored due to size. Scratch/probe run directories
(`runs/_*/`) are ignored. The committed `figures/` directory (training
curves + `summary.json`, written by the `plots` stage) summarizes the
experiment evidence.

