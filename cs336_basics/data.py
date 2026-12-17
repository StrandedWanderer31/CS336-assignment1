"""Data loading (CS336 Assignment 1, §5.1 data_loading)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random contiguous windows; targets are inputs shifted by one.

    Valid start indices are [0, len(dataset) - context_length - 1] inclusive so
    that both x = data[s : s+ctx] and y = data[s+1 : s+ctx+1] fit in the array.
    """
    n = len(dataset)
    max_start = n - context_length  # exclusive upper bound for randint
    if max_start <= 0:
        raise ValueError("Dataset too short for the requested context length")
    # OWT encodings exceed 2**31 tokens; the platform default randint dtype
    # (int32 on Windows) would overflow, so request int64 only when needed.
    if max_start > np.iinfo(np.int32).max:
        starts = np.random.randint(0, max_start, size=batch_size, dtype=np.int64)
    else:
        starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([dataset[s : s + context_length] for s in starts])
    y = np.stack([dataset[s + 1 : s + context_length + 1] for s in starts])
    x_t = torch.from_numpy(np.ascontiguousarray(x)).long().to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(y)).long().to(device)
    return x_t, y_t