"""Causal, group-safe time-index sampling for bounded training runs."""

from __future__ import annotations

import numpy as np
import torch


def _sequence_blocks(data, indices: np.ndarray, chunk_size: int) -> list[np.ndarray]:
    resets = {int(value) for value in data.metadata.get("sequence_reset_indices", [0])}
    groups = data.metadata.get("groups_by_time")
    blocks: list[np.ndarray] = []
    run_start = 0
    for position in range(1, len(indices) + 1):
        boundary = position == len(indices)
        if not boundary:
            current = int(indices[position])
            previous = int(indices[position - 1])
            boundary = current != previous + 1 or current in resets
            if groups is not None and not boundary:
                boundary = groups[current] != groups[previous]
        if not boundary:
            continue
        run = indices[run_start:position]
        blocks.extend(
            run[start : start + chunk_size]
            for start in range(0, len(run), chunk_size)
            if len(run[start : start + chunk_size])
        )
        run_start = position
    return blocks


def _select_blocks(blocks: list[np.ndarray], count: int) -> list[np.ndarray]:
    if count >= len(blocks):
        return list(blocks)
    longest = max(len(block) for block in blocks)
    full = [block for block in blocks if len(block) == longest]
    pool = full if len(full) >= count else blocks
    positions = np.linspace(0, len(pool) - 1, num=count, dtype=np.int64)
    return [pool[int(position)] for position in positions]


def training_indices(
    data,
    max_steps: int | None,
    labels: np.ndarray | None = None,
    sequence_chunk: int = 16,
    min_positive_chunk_fraction: float = 0.25,
) -> torch.Tensor:
    """Subsample causal chunks without crossing groups or source resets."""

    if data.split is None or data.split.train.size == 0:
        raise ValueError("processed dataset has no non-empty train split")
    indices = data.split.train
    if max_steps is not None:
        if int(max_steps) <= 0:
            raise ValueError("--max-steps must be positive when supplied")
        limit = min(int(max_steps), int(indices.size))
        chunk_size = max(1, min(int(sequence_chunk), limit))
        if not 0.0 < float(min_positive_chunk_fraction) <= 0.5:
            raise ValueError("min_positive_chunk_fraction must be in (0, 0.5]")
        blocks = _sequence_blocks(data, indices, chunk_size)
        block_count = min(len(blocks), int(np.ceil(limit / chunk_size)))
        if labels is not None:
            positive_blocks = []
            negative_blocks = []
            for block in blocks:
                target = (
                    positive_blocks
                    if np.asarray(labels)[block].reshape(len(block), -1).any()
                    else negative_blocks
                )
                target.append(block)
            if positive_blocks and negative_blocks:
                if limit < 2:
                    raise ValueError(
                        "classification --max-steps must be at least 2 to cover both classes"
                    )
                # A configured minimum of causal chunks must expose the rare
                # class. Class weights still reflect selected element counts.
                positive_count = min(
                    len(positive_blocks),
                    max(1, int(round(block_count * min_positive_chunk_fraction))),
                )
                negative_count = min(len(negative_blocks), block_count - positive_count)
                positive_count = min(len(positive_blocks), block_count - negative_count)
                blocks = _select_blocks(positive_blocks, positive_count) + _select_blocks(
                    negative_blocks, negative_count
                )
            else:
                blocks = _select_blocks(blocks, block_count)
        else:
            blocks = _select_blocks(blocks, block_count)
        indices = np.sort(np.concatenate(blocks))[:limit]
    if indices.size == 0:
        raise ValueError("--max-steps selected an empty train split")
    return torch.as_tensor(indices, dtype=torch.long)


__all__ = ["training_indices"]
