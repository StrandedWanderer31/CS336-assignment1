"""Byte-level BPE training (CS336 Assignment 1, §2.5 train_bpe).

Implements GPT-2 style pre-tokenization, pair counting with an inverted index
for incremental updates, and optional multiprocessing over file chunks whose
boundaries are aligned to ``<|endoftext|>`` (see pretokenization_example.py).

Tie-breaking rule required by the handout: among pairs with the maximal count,
pick the lexicographically largest pair.
"""

from __future__ import annotations

import gzip
import heapq
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import regex

from .pretokenization_example import find_chunk_boundaries

# GPT-2 pre-tokenization regex (requires the `regex` package for \p{L}/\p{N}).
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_PAT = regex.compile(PAT)


def _count_chunk(
    args: tuple[str | os.PathLike, int, int, list[str]],
) -> Counter[tuple[bytes, ...]]:
    """Pre-tokenize one [start, end) byte range and count pre-token occurrences."""
    path, start, end, special_tokens = args
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    if special_tokens:
        pattern = "|".join(re.escape(s) for s in sorted(special_tokens, key=len, reverse=True))
        pieces = re.split(pattern, chunk)
    else:
        pieces = [chunk]
    counts: Counter[tuple[bytes, ...]] = Counter()
    for piece in pieces:
        for m in _PAT.finditer(piece):
            counts[tuple(bytes([b]) for b in m.group().encode("utf-8"))] += 1
    return counts


class _NegPair:
    """Heap wrapper reversing pair order so a min-heap pops the lexicographically
    largest pair among equal counts (the handout tie-break rule)."""

    __slots__ = ("p",)

    def __init__(self, p: tuple[bytes, bytes]):
        self.p = p

    def __lt__(self, other: "_NegPair") -> bool:
        return self.p > other.p


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer.

    Returns (vocab, merges) where vocab maps ids to byte strings (ids 0..255 are
    the raw bytes, special tokens are appended next) and merges are ordered by
    creation time. Special tokens act as hard boundaries and never participate
    in merge statistics.
    """
    input_path = Path(input_path)
    if num_processes is None:
        num_processes = min(8, os.cpu_count() or 1)

    split_token = (special_tokens[0] if special_tokens else "<|endoftext|>").encode("utf-8")
    opener = gzip.open if str(input_path).endswith(".gz") else open
    with opener(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, split_token)

    jobs = [(str(input_path), s, e, list(special_tokens)) for s, e in zip(boundaries[:-1], boundaries[1:]) if e > s]
    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()
    if len(jobs) > 1 and num_processes > 1:
        with ProcessPoolExecutor(max_workers=num_processes) as pool:
            for c in pool.map(_count_chunk, jobs):
                pretoken_counts.update(c)
    else:
        for job in jobs:
            pretoken_counts.update(_count_chunk(job))

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for s in special_tokens:
        b = s.encode("utf-8")
        if b not in vocab.values():
            vocab[len(vocab)] = b

    num_merges = vocab_size - len(vocab)
    merges: list[tuple[bytes, bytes]] = []
    if num_merges <= 0 or not pretoken_counts:
        return vocab, merges

    # words[i] = mutable list of token byte-strings for pre-token i
    words = [list(pretoken) for pretoken in pretoken_counts]
    word_freq = list(pretoken_counts.values())
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    # Inverted index: pair -> set of word indices containing that pair.
    pair_to_words: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)
    for wi, word in enumerate(words):
        freq = word_freq[wi]
        for a, b in zip(word[:-1], word[1:]):
            pair = (a, b)
            pair_counts[pair] += freq
            pair_to_words[pair].add(wi)

    # Lazy max-heap of (-count, reversed-lex pair). Entries are validated
    # against pair_counts on pop, so stale entries are skipped. This is exactly
    # equivalent to max(pair_counts, key=(count, pair)) each iteration.
    heap = [(-c, _NegPair(p)) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    def _push(p: tuple[bytes, bytes]) -> None:
        heapq.heappush(heap, (-pair_counts[p], _NegPair(p)))

    import time as _time
    _t0 = _time.time()
    for it in range(num_merges):
        # Max count; ties broken by lexicographically largest pair.
        while True:
            if not heap:
                return vocab, merges
            neg_c, negp = heap[0]
            p = negp.p
            if pair_counts.get(p) == -neg_c:
                break
            heapq.heappop(heap)  # stale entry
        heapq.heappop(heap)
        best_pair = p
        a, b = best_pair
        merged = a + b
        vocab[len(vocab)] = merged
        merges.append((a, b))
        if (it + 1) % 2000 == 0:
            print(f"[train_bpe] merge {it + 1}/{num_merges} "
                  f"({_time.time() - _t0:.0f}s, {len(pair_counts)} live pairs)", flush=True)

        affected = pair_to_words.pop(best_pair, set())
        del pair_counts[best_pair]
        for wi in affected:
            word = words[wi]
            freq = word_freq[wi]
            i = 0
            while i < len(word) - 1:
                if word[i] == a and word[i + 1] == b:
                    # Remove contributions of the old adjacent pairs.
                    # NOTE: pair_to_words is kept as a *superset* index. A word
                    # may contain the same neighbouring pair several times, so
                    # decrementing one occurrence must NOT drop the word from
                    # the index. Entries are only removed when the global count
                    # reaches zero (then no word can contain the pair).
                    if i > 0:
                        left = (word[i - 1], a)
                        pair_counts[left] -= freq
                        if pair_counts[left] <= 0:
                            del pair_counts[left]
                            pair_to_words.pop(left, None)
                        else:
                            _push(left)
                    if i + 2 < len(word):
                        right = (b, word[i + 2])
                        pair_counts[right] -= freq
                        if pair_counts[right] <= 0:
                            del pair_counts[right]
                            pair_to_words.pop(right, None)
                        else:
                            _push(right)
                    word[i : i + 2] = [merged]
                    # Add contributions of the new adjacent pairs.
                    if i > 0:
                        left_new = (word[i - 1], merged)
                        pair_counts[left_new] += freq
                        pair_to_words[left_new].add(wi)
                        _push(left_new)
                    if i + 1 < len(word):
                        right_new = (merged, word[i + 1])
                        pair_counts[right_new] += freq
                        pair_to_words[right_new].add(wi)
                        _push(right_new)
                    # Do not advance i: a merged token can merge again with its
                    # right neighbour (e.g. a a a a -> [aa, aa] -> aaa...).
                else:
                    i += 1

    return vocab, merges


def save_vocab_and_merges(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: str | os.PathLike,
    merges_path: str | os.PathLike,
) -> None:
    """Serialize vocab/merges in the GPT-2 byte-to-unicode text format."""
    from .tokenizer import gpt2_bytes_to_unicode

    b2u = gpt2_bytes_to_unicode()
    vocab_str = {"".join(b2u[b] for b in token): idx for idx, token in vocab.items()}
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_str, f, ensure_ascii=False, indent=1)
    with open(merges_path, "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for a, b in merges:
            a_str = "".join(b2u[x] for x in a)
            b_str = "".join(b2u[x] for x in b)
            f.write(f"{a_str} {b_str}\n")