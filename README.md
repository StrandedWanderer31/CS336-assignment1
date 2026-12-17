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


## 实现说明（中文）

本仓库为 CS336 Assignment 1 的完整实现。全部算法按作业约束从零编写（仅使用
`nn.Parameter`、`nn` 容器类、`optim.Optimizer` 基类、`trunc_normal_` 与基础 torch
算子；未使用 `nn.Linear`/`nn.Embedding`/`F.*`/融合注意力/内置 AdamW）。

### 新增文件（`cs336_basics/`）

| 文件 | 内容 | 对应题目 |
|---|---|---|
| `bpe.py` | 字节级 BPE 训练（GPT-2 预分词正则、特殊 token 硬边界、增量 pair 计数、字典序并列取大、多进程分块预分词） | train_bpe |
| `tokenizer.py` | `Tokenizer` 类（encode / 流式 encode_iterable / decode / from_files） | tokenizer |
| `nn_utils.py` | 数值稳定的 softmax、silu、cross_entropy（logsumexp 形式） | softmax / positionwise_feedforward / cross_entropy |
| `model.py` | Linear、Embedding、RMSNorm、RoPE、SDPA、SwiGLU、因果 MHSA、TransformerBlock、TransformerLM；含消融开关（`use_rope`/`use_norm`/`norm_position`/`ffn_type`）与 `tie_weights` 权重绑定（排行榜修改） | §3 全部代码题、leaderboard |
| `optim.py` | `AdamW(Optimizer)`，解耦权重衰减 | adamw |
| `schedule.py` | cosine warmup 学习率调度；全局 L2 梯度裁剪 | learning_rate_schedule / gradient_clipping |
| `data.py` | `get_batch` 随机起点批采样（语料超 2^31 tokens 时自动用 int64） | data_loading |
| `checkpoint.py` | save/load_checkpoint | checkpointing |
| `train.py` | CLI 训练循环：memmap 数据、jsonl 日志、定期验证/checkpoint、--resume、--grad-accum、TF32、显存峰值打印、消融开关 | training_together / experiment_log |
| `generate.py` | 温度 + top-p 采样生成，遇 EOS 停止 | decoding / generate |
| `train_bpe_script.py` | BPE 训练计时/内存/最长 token/压缩率/全量编码统计 | train_bpe_tinystories / train_bpe_expts_owt |
| `tokenizer_experiments.py` | 压缩率/吞吐交叉语料实验 | tokenizer_experiments |
| `lr_toy_experiment.py` | toy SGD 学习率实验 | learning_rate_tuning |
| `resource_accounting.py` | 参数量/FLOPs/内存/训练时长核算 | transformer_accounting / adamw_accounting |
| `plot_results.py` | 训练曲线绘图与结果汇总 | experiment_log |
| `run_experiments.py` | 全部实验的分阶段编排（可断点续跑） | §7 全部实验 |

### 修改的原有文件

- `tests/adapters.py`：重写为纯胶水代码，把 21 个 `run_*`/`get_*` 测试接口接到上述实现（不含实质算法逻辑）。
- `tests/test_tokenizer.py`：仅加 Windows 兼容垫片（`import resource` 失败时置 None、内存限制装饰器直通），**未改动任何断言**。
- `cs336_basics/pretokenization_example.py`：把文件末尾的演示代码包进 `if __name__ == "__main__":`（`find_chunk_boundaries` 原样复用）。
- `README.md`：本说明。

### 最终结果摘要

- 单元测试：**46 passed, 2 skipped（Windows 上跳过 2 个 Linux 专属内存测试），0 failed**。
- TinyStories 基线（bs=64、20000 步、327.68M tokens）：val loss **1.3495**（作业要求 ≤1.45）。
- OpenWebText 主实验：val loss 4.0141。
- 排行榜修改（输入 embedding 与输出头权重绑定）：val loss **3.8988**，参数从 45.22M 降到 28.84M（−36%），优于作业基线 5.0。
- 实验证据：`runs/`（训练日志、配置、分词器产物、生成样本、显存探针 JSON）、`figures/`（全部训练曲线与 `summary.json`）；checkpoint（`*.pt`）与编码语料（`*.npy`）因体积过大未提交。

完整分析见提交的 PDF 报告（Canvas）。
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

