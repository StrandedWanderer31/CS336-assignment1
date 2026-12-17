"""tokenizer_experiments (CS336 Assignment 1 §2.7).

(a) compression ratios of TS/OWT tokenizers on their own corpora (10 docs each)
(b) TS tokenizer applied to OWT samples
(c) encoding throughput + Pile (825GB) time estimate
(d) full-corpus uint16 encoding is done by train_bpe_script.py

Usage:
    python -m cs336_basics.tokenizer_experiments --data-dir ../data --tokenizer-dir runs/tokenizers
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .tokenizer import Tokenizer
from .train_bpe_script import compression_stats, iter_chunks, sample_documents_stream

SPECIAL = ["<|endoftext|>"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="../data")
    p.add_argument("--tokenizer-dir", default="runs/tokenizers")
    p.add_argument("--out", default="runs/tokenizer_experiments.json")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    tok_dir = Path(args.tokenizer_dir)

    ts_tok = Tokenizer.from_files(tok_dir / "ts_vocab.json", tok_dir / "ts_merges.txt", SPECIAL)
    owt_tok = Tokenizer.from_files(tok_dir / "owt_vocab.json", tok_dir / "owt_merges.txt", SPECIAL)

    ts_path = data_dir / "TinyStoriesV2-GPT4-train.txt"
    owt_path = data_dir / "owt_train.txt"
    if not owt_path.exists():
        owt_path = owt_path.with_suffix(".txt.gz")
    ts_docs = sample_documents_stream(ts_path)
    owt_docs = sample_documents_stream(owt_path)

    results = {
        "ts_tokenizer_on_ts": compression_stats(ts_tok, ts_docs),
        "owt_tokenizer_on_owt": compression_stats(owt_tok, owt_docs),
        "ts_tokenizer_on_owt": compression_stats(ts_tok, owt_docs),
        "owt_tokenizer_on_ts": compression_stats(owt_tok, ts_docs),
    }

    # Throughput on ~2MB of each corpus (streamed head, no full read).
    for name, tok, path in [("ts", ts_tok, ts_path), ("owt", owt_tok, owt_path)]:
        sample = ""
        for chunk in iter_chunks(path, chunk_chars=1_000_000):
            sample += chunk
            if len(sample) >= 2_000_000:
                break
        sample = sample[:2_000_000]
        nbytes = len(sample.encode("utf-8"))
        t0 = time.time()
        tok.encode(sample)
        dt = time.time() - t0
        results[f"{name}_throughput"] = {
            "bytes": nbytes,
            "seconds": dt,
            "bytes_per_s": nbytes / dt,
            "pile_825GB_hours": 825e9 / (nbytes / dt) / 3600,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()