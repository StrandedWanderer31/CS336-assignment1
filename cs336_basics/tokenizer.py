"""BPE tokenizer (CS336 Assignment 1, §2.6 tokenizer).

Byte-level tokenizer with GPT-2 pre-tokenization, merge application in training
order, special-token hard boundaries, and a constant-memory streaming encoder.
"""

from __future__ import annotations

import functools
import json
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import regex

from .bpe import PAT

_PAT = regex.compile(PAT)


@functools.lru_cache(maxsize=1)
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """GPT-2 mapping from raw byte values to printable unicode characters."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(vocab)
        self.merges: list[tuple[bytes, bytes]] = list(merges)
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []

        self.token_to_id: dict[bytes, int] = {token: idx for idx, token in self.vocab.items()}
        # Append any special tokens missing from the vocabulary.
        for s in self.special_tokens:
            b = s.encode("utf-8")
            if b not in self.token_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = b
                self.token_to_id[b] = new_id

        # Merge rank: earlier merges are applied first.
        self.merge_rank: dict[tuple[bytes, bytes], int] = {pair: i for i, pair in enumerate(self.merges)}

        # Longest special token first so overlapping specials match greedily.
        self._special_sorted = sorted(self.special_tokens, key=len, reverse=True)
        self._special_pattern = (
            re.compile("|".join(re.escape(s) for s in self._special_sorted)) if self._special_sorted else None
        )

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        b2u = gpt2_bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}
        with open(vocab_filepath, encoding="utf-8") as f:
            vocab_str = json.load(f)
        vocab = {idx: bytes(u2b[ch] for ch in token) for token, idx in vocab_str.items()}
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split(" ")
                if len(parts) != 2:
                    continue
                merges.append((bytes(u2b[ch] for ch in parts[0]), bytes(u2b[ch] for ch in parts[1])))
        return cls(vocab, merges, special_tokens)

    def _apply_merges(self, pieces: list[bytes]) -> list[int]:
        """Apply BPE merges to one pre-token (list of single bytes)."""
        if len(pieces) == 1:
            return [self.token_to_id[pieces[0]]]
        while len(pieces) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(pieces) - 1):
                rank = self.merge_rank.get((pieces[i], pieces[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_i = i
            if best_i < 0:
                break
            pieces[best_i : best_i + 2] = [pieces[best_i] + pieces[best_i + 1]]
        return [self.token_to_id[p] for p in pieces]

    def _encode_text(self, text: str) -> Iterator[int]:
        """Encode text without special tokens (pre-tokenize + merge)."""
        for m in _PAT.finditer(text):
            piece = m.group()
            yield from self._apply_merges([bytes([b]) for b in piece.encode("utf-8")])

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self._special_pattern is None:
            ids.extend(self._encode_text(text))
            return ids
        pos = 0
        for m in self._special_pattern.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_text(text[pos : m.start()]))
            ids.append(self.token_to_id[m.group().encode("utf-8")])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_text(text[pos:]))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Stream-encode an iterable of text chunks with constant memory.

        Holds back a bounded tail of the buffer so that nothing that could
        still change when more text arrives is emitted early:
          * any suffix that is a (partial or complete) special token, and
          * the last pre-token, which may grow across the chunk boundary
            (words, whitespace runs, punctuation runs, ...).
        Everything before that tail is final and safe to encode.
        """
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            cut = len(buffer)
            # A special token crossing the boundary: keep the longest suffix
            # that is a prefix of any special token (including a full match,
            # which must not be pre-tokenized as ordinary text).
            for s in self.special_tokens:
                for k in range(len(s), 0, -1):
                    if buffer.endswith(s[:k]):
                        cut = min(cut, len(buffer) - k)
                        break
            # The last pre-token may extend into the next chunk; hold it back.
            last_start = 0
            for m in _PAT.finditer(buffer):
                last_start = m.start()
            cut = min(cut, last_start)
            if cut <= 0:
                continue
            final, buffer = buffer[:cut], buffer[cut:]
            yield from self.encode(final)
        if buffer:
            yield from self.encode(buffer)

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")