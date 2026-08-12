"""Bounded streaming batches for the N1 anchor prerequisite, without targets."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from autorole.data.n1_anchor_manifests import ANCHOR_INPUT_DIMS, validate_split_manifest


ReadSlice = Callable[[str, int, int], "StreamingSlice"]


@dataclass(frozen=True)
class StreamingSlice:
    """Reader-owned identity prevents a callback from silently serving another range."""

    group_id: str
    start: int
    stop: int
    values: np.ndarray
    observed_mask: np.ndarray


@dataclass(frozen=True)
class StreamingAnchorBatch:
    dataset_id: str
    split: str
    group_id: str
    start: int
    stop: int
    reset: bool
    values: np.ndarray
    observed_mask: np.ndarray


class StreamingAnchorBatchIterator:
    """Read one bounded span at a time; it never materializes all temporal targets."""

    materializes_full_targets = False

    def __init__(
        self, dataset_id: str, split_manifest: Mapping[str, object], split: str,
        read_slice: ReadSlice, *, batch_steps: int,
    ) -> None:
        if dataset_id not in ANCHOR_INPUT_DIMS:
            raise ValueError("streaming dataset is not an N1 anchor")
        manifest = validate_split_manifest(split_manifest)
        if manifest["status"] != "READY" or manifest["dataset_id"] != dataset_id:
            raise ValueError("streaming requires a READY manifest for its own dataset")
        if split not in {"train", "val", "test"}:
            raise ValueError("streaming split is invalid")
        if not callable(read_slice):
            raise ValueError("streaming reader must be callable")
        if type(batch_steps) is not int or batch_steps <= 0:
            raise ValueError("batch steps must be a positive integer")
        self._dataset_id, self._manifest, self._split = dataset_id, manifest, split
        self._read_slice, self.max_live_time_steps = read_slice, batch_steps
        self._spans = tuple(item for item in manifest["spans"] if item["split"] == split)

    def __iter__(self) -> Iterator[StreamingAnchorBatch]:
        for span in self._spans:
            start, stop = span["start"], span["stop"]
            for chunk_start in range(start, stop, self.max_live_time_steps):
                chunk_stop = min(chunk_start + self.max_live_time_steps, stop)
                chunk = self._read_slice(span["group_id"], chunk_start, chunk_stop)
                self._validate_chunk(chunk, span["group_id"], chunk_start, chunk_stop)
                yield StreamingAnchorBatch(
                    self._dataset_id, self._split, span["group_id"], chunk_start, chunk_stop,
                    chunk_start == start, chunk.values, chunk.observed_mask,
                )

    def _validate_chunk(self, chunk: StreamingSlice, group_id: str, start: int, stop: int) -> None:
        if not isinstance(chunk, StreamingSlice) or (chunk.group_id, chunk.start, chunk.stop) != (group_id, start, stop):
            raise ValueError("streaming reader returned a different group or range")
        array, observed = np.asarray(chunk.values), np.asarray(chunk.observed_mask)
        expected = (stop - start,)
        if array.dtype != np.float32 or array.ndim != 3 or array.shape[0] != expected[0] or array.shape[-1] != ANCHOR_INPUT_DIMS[self._dataset_id]:
            raise ValueError("streaming batch input dimension or temporal shape is invalid")
        if observed.shape != array.shape or not np.isin(observed, (0, 1)).all():
            raise ValueError("streaming batch mask must match values and be binary")
        if not np.isfinite(array[observed.astype(bool)]).all():
            raise ValueError("streaming observed values must be finite")


__all__ = ["ReadSlice", "StreamingAnchorBatch", "StreamingAnchorBatchIterator", "StreamingSlice"]
