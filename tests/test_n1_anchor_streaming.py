"""Streaming-only fixture coverage for the N1 Intel prerequisite."""

from __future__ import annotations

import numpy as np
import pytest

from autorole.data.n1_anchor_manifests import SplitSpan, build_split_manifest
from autorole.data.n1_anchor_streaming import StreamingAnchorBatchIterator, StreamingSlice


def _split() -> dict[str, object]:
    return build_split_manifest("intel_lab", (
        SplitSpan("train-a", "train", 0, 5, "reset-a"),
        SplitSpan("train-b", "train", 5, 9, "reset-b"),
        SplitSpan("val-a", "val", 9, 11, "reset-c"),
        SplitSpan("test-a", "test", 11, 12, "reset-d"),
    ))


def test_streaming_iterator_is_group_reset_safe_and_bounded() -> None:
    values = np.arange(12 * 3 * 4, dtype=np.float32).reshape(12, 3, 4)
    calls: list[tuple[str, int, int]] = []

    def read_slice(group_id: str, start: int, stop: int) -> StreamingSlice:
        calls.append((group_id, start, stop))
        return StreamingSlice(group_id, start, stop, values[start:stop], np.ones_like(values[start:stop], dtype=np.uint8))

    iterator = StreamingAnchorBatchIterator("intel_lab", _split(), "train", read_slice, batch_steps=2)
    batches = list(iterator)
    assert [(batch.group_id, batch.start, batch.stop, batch.reset) for batch in batches] == [
        ("train-a", 0, 2, True), ("train-a", 2, 4, False), ("train-a", 4, 5, False),
        ("train-b", 5, 7, True), ("train-b", 7, 9, False),
    ]
    assert max(stop - start for _, start, stop in calls) == 2
    assert iterator.max_live_time_steps == 2
    assert iterator.materializes_full_targets is False


def test_streaming_iterator_rejects_cross_group_shape_and_mask_attacks() -> None:
    split = _split()
    calls: list[tuple[str, int, int]] = []

    def bounded(group_id: str, start: int, stop: int) -> StreamingSlice:
        calls.append((group_id, start, stop))
        return StreamingSlice(group_id, start, stop, np.zeros((stop - start, 3, 4), np.float32), np.ones((stop - start, 3, 4), np.uint8))

    # A requested batch larger than a group is clipped to that group, never merged.
    assert [(row.group_id, row.start, row.stop) for row in StreamingAnchorBatchIterator(
        "intel_lab", split, "train", bounded, batch_steps=6
    )] == [("train-a", 0, 5), ("train-b", 5, 9)]

    def bad_shape(group_id: str, start: int, stop: int) -> StreamingSlice:
        width = stop - start
        return StreamingSlice(group_id, start, stop, np.zeros((width, 3, 3), np.float32), np.ones((width, 3, 3), np.uint8))

    with pytest.raises(ValueError, match="input dimension"):
        next(iter(StreamingAnchorBatchIterator("intel_lab", split, "train", bad_shape, batch_steps=2)))

    def bad_mask(group_id: str, start: int, stop: int) -> StreamingSlice:
        width = stop - start
        return StreamingSlice(group_id, start, stop, np.zeros((width, 3, 4), np.float32), np.full((width, 3, 4), 2, np.uint8))

    with pytest.raises(ValueError, match="binary"):
        next(iter(StreamingAnchorBatchIterator("intel_lab", split, "train", bad_mask, batch_steps=2)))

    def wrong_range(group_id: str, start: int, stop: int) -> StreamingSlice:
        return StreamingSlice(group_id, start + 1, stop, np.zeros((stop - start, 3, 4), np.float32), np.ones((stop - start, 3, 4), np.uint8))

    with pytest.raises(ValueError, match="different group or range"):
        next(iter(StreamingAnchorBatchIterator("intel_lab", split, "train", wrong_range, batch_steps=2)))
