"""Train BPE tokenizers on TinyStories / OpenWebText and report stats.

Implements train_bpe_tinystories, train_bpe_expts_owt and the compression-ratio
part of tokenizer_experiments. Saves vocab/merges + a JSON stats file.

Full-corpus encoding is streamed and parallelized at <|endoftext|> document
boundaries (special tokens are hard boundaries, so chunking there yields
exactly the same ids as a single sequential encode).

Usage:
    python -m cs336_basics.train_bpe_script --corpus ts --data-dir ../data --out-dir runs/tokenizers
    python -m cs336_basics.train_bpe_script --corpus owt --data-dir ../data --out-dir runs/tokenizers
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psutil

from .bpe import save_vocab_and_merges, train_bpe
from .tokenizer import Tokenizer

SPECIAL = ["<|endoftext|>"]
SEP = "<|endoftext|>"


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return f.read()
    return path.read_text(encoding="utf-8", errors="ignore")


def iter_chunks(path: Path, chunk_chars: int = 8_000_000):
    """Stream a (possibly gzipped) text file in fixed-size character chunks."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(chunk_chars)
            if not chunk:
                break
            yield chunk


def sample_documents_stream(path: Path, n_docs: int = 10, max_doc_chars: int = 20000,
                            max_scan_chars: int = 150_000_000) -> list[str]:
    """Sample documents spread across the file without loading it all.

    Scans at most max_scan_chars characters; keeps the first document whose
    start offset falls in each of n_docs equal-size buckets of the scan range.
    """
    buckets: list[str | None] = [None] * n_docs
    buf = ""
    buf_start = 0  # file offset of buf[0]
    scanned = 0
    for chunk in iter_chunks(path, chunk_chars=4_000_000):
        buf += chunk
        parts = buf.split(SEP)
        buf = parts.pop()  # incomplete tail
        pos = buf_start
        for doc in parts:
            start = pos
            pos += len(doc) + len(SEP)
            if not doc.strip():
                continue
            b = min(start * n_docs // max_scan_chars, n_docs - 1)
            if buckets[b] is None:
                buckets[b] = doc[:max_doc_chars]
        buf_start = pos
        scanned += len(chunk)
        if scanned >= max_scan_chars:
            break
    if buf.strip() and all(b is None for b in buckets):
        buckets[0] = buf[:max_doc_chars]
    return [b for b in buckets if b is not None][:n_docs]


def sample_documents(text: str, n_docs: int = 10, max_doc_chars: int = 20000) -> list[str]:
    docs = [d for d in text.split(SEP) if d.strip()]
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


_WORKER_TOK: Tokenizer | None = None


def _init_worker(vocab_path: str, merges_path: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = Tokenizer.from_files(vocab_path, merges_path, SPECIAL)


def _encode_segment(seg: str):
    import numpy as np

    return np.array(_WORKER_TOK.encode(seg), dtype=np.uint16)


def iter_segments(path: Path, target_chars: int = 4_000_000):
    """Yield text segments cut only at <|endoftext|> boundaries.

    The separator is kept at the end of each segment, so concatenating the
    per-segment encodings equals encoding the whole file sequentially.
    """
    buf = ""
    for chunk in iter_chunks(path):
        buf += chunk
        while True:
            idx = buf.find(SEP, target_chars)
            if idx < 0:
                break
            end = idx + len(SEP)
            yield buf[:end]
            buf = buf[end:]
    if buf:
        yield buf


def encode_corpus_parallel(tokenizer: Tokenizer, path: Path, out_path: Path,
                           vocab_path: Path, merges_path: Path,
                           num_workers: int | None = None) -> dict:
    """Encode a whole corpus to a uint16 .npy with bounded memory.

    Segments are cut at special-token boundaries and encoded in worker
    processes; results are appended to a raw ids file in submission order,
    then wrapped with a .npy header.
    """
    import numpy as np
    from concurrent.futures import FIRST_COMPLETED, wait

    num_workers = num_workers or min(12, os.cpu_count() or 1)
    raw_path = out_path.with_suffix(".raw")
    total = 0
    t0 = time.time()
    # Bounded in-flight submission: executor.map would eagerly submit every
    # segment of the whole corpus (11.9GB for OWT) and exhaust memory.
    max_inflight = num_workers * 3
    with open(raw_path, "wb") as raw, ProcessPoolExecutor(
        max_workers=num_workers, initializer=_init_worker,
        initargs=(str(vocab_path), str(merges_path)),
    ) as ex:
        seg_iter = iter_segments(path)
        pending: dict = {}
        results: dict = {}
        next_submit = 0
        next_write = 0
        exhausted = False
        while True:
            while not exhausted and len(pending) < max_inflight:
                try:
                    seg = next(seg_iter)
                except StopIteration:
                    exhausted = True
                    break
                pending[ex.submit(_encode_segment, seg)] = next_submit
                next_submit += 1
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                results[pending.pop(fut)] = fut.result()
            while next_write in results:
                arr = results.pop(next_write)
                arr.tofile(raw)
                total += len(arr)
                next_write += 1
            if next_write % 200 == 0:
                print(f"[encode] {next_write} segments, {total:,} tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)
    dt = time.time() - t0
    with open(out_path, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": "<u2", "fortran_order": False, "shape": (total,)})
        with open(raw_path, "rb") as raw:
            while True:
                block = raw.read(64 * 1024 * 1024)
                if not block:
                    break
                f.write(block)
    raw_path.unlink()
    return {"num_tokens": total, "seconds": dt, "out": str(out_path)}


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
        train_path = data_dir / "owt_train.txt"
        valid_path = data_dir / "owt_valid.txt"
        if not train_path.exists():
            train_path = train_path.with_suffix(".txt.gz")
        if not valid_path.exists():
            valid_path = valid_path.with_suffix(".txt.gz")
        vocab_size = 32000

    vocab_path = out_dir / f"{args.corpus}_vocab.json"
    merges_path = out_dir / f"{args.corpus}_merges.txt"
    stats_path = out_dir / f"{args.corpus}_stats.json"

    if vocab_path.exists() and merges_path.exists() and stats_path.exists():
        # Resumable: reuse the previously trained tokenizer and stats.
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        tokenizer = Tokenizer.from_files(vocab_path, merges_path, SPECIAL)
        print(f"reusing existing {args.corpus} tokenizer (train_time_s={stats['train_time_s']:.1f})", flush=True)
    else:
        proc = psutil.Process()
        mem_before = proc.memory_info().rss
        t0 = time.time()
        vocab, merges = train_bpe(train_path, vocab_size, SPECIAL, num_processes=args.num_processes)
        train_time = time.time() - t0
        mem_peak = proc.memory_info().rss
        save_vocab_and_merges(vocab, merges, vocab_path, merges_path)
        longest = max((v for k, v in vocab.items() if k >= 256 + len(SPECIAL)), key=len, default=b"")
        tokenizer = Tokenizer(vocab, merges, SPECIAL)

        stats = {
            "corpus": args.corpus,
            "vocab_size": vocab_size,
            "num_merges": len(merges),
            "train_time_s": train_time,
            "rss_peak_mb": mem_peak / 1e6,
            "rss_delta_mb": (mem_peak - mem_before) / 1e6,
            "longest_token": longest.decode("utf-8", errors="replace"),
            "longest_token_bytes": len(longest),
            "train_file_bytes": train_path.stat().st_size,
            "valid_file_bytes": valid_path.stat().st_size,
        }
        # Persist timing immediately so a later sampling crash cannot lose it.
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        stats["train_compression"] = compression_stats(tokenizer, sample_documents_stream(train_path))
        stats["valid_compression"] = compression_stats(tokenizer, sample_documents_stream(valid_path))

        # Throughput measurement on a ~1MB sample (first chunk only).
        sample_text = next(iter_chunks(train_path, chunk_chars=1_000_000))[:1_000_000]
        t0 = time.time()
        tokenizer.encode(sample_text)
        enc_time = time.time() - t0
        stats["encode_throughput_bytes_per_s"] = len(sample_text.encode("utf-8")) / enc_time
        stats["pile_825GB_hours_estimate"] = 825e9 / stats["encode_throughput_bytes_per_s"] / 3600

        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)

    if not args.skip_encode:
        for split, path in [("train", train_path), ("valid", valid_path)]:
            out_path = data_dir / f"{args.corpus}_{split}_ids.npy"
            if out_path.exists():
                print(f"skip encode {args.corpus} {split} (exists)", flush=True)
                continue
            info = encode_corpus_parallel(tokenizer, path, out_path, vocab_path, merges_path,
                                          num_workers=args.num_processes)
            print(f"{args.corpus} {split}: {info['num_tokens']:,} tokens, "
                  f"{info['seconds']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()