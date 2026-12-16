"""Train BPE tokenizers on TinyStories / OpenWebText and report stats.

Implements train_bpe_tinystories, train_bpe_expts_owt and the compression-ratio
part of tokenizer_experiments. Saves vocab/merges + a JSON stats file.

Usage:
    python -m cs336_basics.train_bpe_script --corpus ts --data-dir ../data --out-dir runs/tokenizers
    python -m cs336_basics.train_bpe_script --corpus owt --data-dir ../data --out-dir runs/tokenizers
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import psutil

from .bpe import save_vocab_and_merges, train_bpe
from .tokenizer import Tokenizer

SPECIAL = ["<|endoftext|>"]


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return path.read_text(encoding="utf-8", errors="ignore")


def sample_documents(text: str, n_docs: int = 10, max_doc_chars: int = 20000) -> list[str]:
    docs = [d for d in text.split("<|endoftext|>") if d.strip()]
    # Spread samples across the corpus instead of taking only the head.
    if len(docs) <= n_docs:
        chosen = docs
    else:
        step = len(docs) // n_docs
        chosen = [docs[i * step] for i in range(n_docs)]
    return [d[:max_doc_chars] for d in chosen]


def compression_stats(tokenizer: Tokenizer, docs: list[str]) -> dict:
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    total_tokens = sum(len(tokenizer.encode(d)) for d in docs)
    return {
        "num_docs": len(docs),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "bytes_per_token": total_bytes / max(total_tokens, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", choices=["ts", "owt"], required=True)
    p.add_argument("--data-dir", default="../data")
    p.add_argument("--out-dir", default="runs/tokenizers")
    p.add_argument("--num-processes", type=int, default=None)
    p.add_argument("--skip-encode", action="store_true", help="Only train + stats, skip full-corpus encoding")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.corpus == "ts":
        train_path = data_dir / "TinyStoriesV2-GPT4-train.txt"
        valid_path = data_dir / "TinyStoriesV2-GPT4-valid.txt"
        vocab_size = 10000
    else:
        train_path = data_dir / "owt_train.txt.gz"
        valid_path = data_dir / "owt_valid.txt.gz"
        vocab_size = 32000

    proc = psutil.Process()
    mem_before = proc.memory_info().rss
    t0 = time.time()
    vocab, merges = train_bpe(train_path, vocab_size, SPECIAL, num_processes=args.num_processes)
    train_time = time.time() - t0
    mem_peak = proc.memory_info().rss

    vocab_path = out_dir / f"{args.corpus}_vocab.json"
    merges_path = out_dir / f"{args.corpus}_merges.txt"
    save_vocab_and_merges(vocab, merges, vocab_path, merges_path)

    longest = max((v for k, v in vocab.items() if k >= 256 + len(SPECIAL)), key=len, default=b"")
    tokenizer = Tokenizer(vocab, merges, SPECIAL)

    train_text = read_text(train_path)
    valid_text = read_text(valid_path)
    docs = sample_documents(train_text)
    stats = {
        "corpus": args.corpus,
        "vocab_size": vocab_size,
        "num_merges": len(merges),
        "train_time_s": train_time,
        "rss_peak_mb": mem_peak / 1e6,
        "rss_delta_mb": (mem_peak - mem_before) / 1e6,
        "longest_token": longest.decode("utf-8", errors="replace"),
        "longest_token_bytes": len(longest),
        "train_compression": compression_stats(tokenizer, docs),
        "valid_compression": compression_stats(tokenizer, sample_documents(valid_text)),
        "train_file_bytes": train_path.stat().st_size,
        "valid_file_bytes": valid_path.stat().st_size,
    }

    # Throughput measurement on a ~1MB sample.
    sample_text = train_text[:1_000_000]
    t0 = time.time()
    ids_sample = tokenizer.encode(sample_text)
    enc_time = time.time() - t0
    stats["encode_throughput_bytes_per_s"] = len(sample_text.encode("utf-8")) / enc_time
    stats["pile_825GB_hours_estimate"] = 825e9 / stats["encode_throughput_bytes_per_s"] / 3600

    with open(out_dir / f"{args.corpus}_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if not args.skip_encode:
        import numpy as np

        for split, text in [("train", train_text), ("valid", valid_text)]:
            t0 = time.time()
            ids = np.array(tokenizer.encode(text), dtype=np.uint16)
            out_path = data_dir / f"{args.corpus}_{split}_ids.npy"
            np.save(out_path, ids)
            print(
                f"{args.corpus} {split}: {len(ids):,} tokens, "
                f"{time.time() - t0:.1f}s -> {out_path}",
                flush=True,
            )


if __name__ == "__main__":
    main()