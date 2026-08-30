"""Minimal heterogeneous batch boundary for cross-dataset pretraining.

Different sensor datasets have different channel and node semantics.  A single
optimizer step therefore contains separate dataset/task microbatches rather
than padding them into one tensor and accidentally treating channels or nodes
as interchangeable.  Dataset adapters and heads stay outside the shared model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from autorole.data.dataset_catalog import dataset_spec


def _binary_mask(value: np.ndarray, *, name: str, shape: tuple[int, ...]) -> np.ndarray:
    mask = np.asarray(value)
    if mask.shape != shape or not np.all(np.isfinite(mask)):
        raise ValueError(f"{name} must match shape {shape} and be finite")
    if np.any((mask != 0) & (mask != 1)):
        raise ValueError(f"{name} must contain binary 0/1 values")
    return mask


@dataclass(frozen=True)
class TemporalTaskBatch:
    """One dataset-specific recurrent microbatch with one task head."""

    dataset_id: str
    task: str
    inputs: np.ndarray
    input_mask: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    reset_mask: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        spec = dataset_spec(self.dataset_id)
        if self.task not in spec.tasks:
            raise ValueError(
                f"unsupported task {self.task!r} for dataset {spec.dataset_id!r}"
            )
        inputs = np.asarray(self.inputs)
        if inputs.ndim != 4 or any(size <= 0 for size in inputs.shape):
            raise ValueError("inputs must have non-empty [batch,time,node,channel] shape")
        if not np.issubdtype(inputs.dtype, np.number):
            raise ValueError("inputs must be numeric")
        input_mask = _binary_mask(
            self.input_mask, name="input_mask", shape=inputs.shape
        )
        if not np.all(np.isfinite(inputs[input_mask.astype(bool)])):
            raise ValueError("observed inputs must be finite")

        targets = np.asarray(self.targets)
        if (
            targets.ndim < 2
            or targets.shape[:2] != inputs.shape[:2]
            or not np.issubdtype(targets.dtype, np.number)
        ):
            raise ValueError("targets must be numeric and start with [batch,time]")
        target_mask = _binary_mask(
            self.target_mask, name="target_mask", shape=targets.shape
        )
        if not np.all(np.isfinite(targets[target_mask.astype(bool)])):
            raise ValueError("observed targets must be finite")

        reset_mask = _binary_mask(
            self.reset_mask, name="reset_mask", shape=inputs.shape[:2]
        ).astype(bool, copy=False)
        if not np.all(reset_mask[:, 0]):
            raise ValueError(
                "the first step of every independent sequence must reset recurrent state"
            )
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")

        object.__setattr__(self, "dataset_id", spec.dataset_id)
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "input_mask", input_mask)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "target_mask", target_mask)
        object.__setattr__(self, "reset_mask", reset_mask)

    @property
    def loss_key(self) -> str:
        return f"{self.dataset_id}/{self.task}"

    @property
    def valid_target_count(self) -> int:
        return int(np.asarray(self.target_mask, dtype=np.int64).sum())

    def as_kwargs(self) -> dict[str, Any]:
        """Return constructor fields for test fixtures and adapter composition."""

        return {
            "dataset_id": self.dataset_id,
            "task": self.task,
            "inputs": self.inputs,
            "input_mask": self.input_mask,
            "targets": self.targets,
            "target_mask": self.target_mask,
            "reset_mask": self.reset_mask,
            "metadata": self.metadata,
        }

    def to_torch(self, *, device: str = "cpu") -> dict[str, Any]:
        """Convert arrays at the trainer boundary while preserving target dtype."""

        import torch

        return {
            "inputs": torch.as_tensor(self.inputs, dtype=torch.float32, device=device),
            "input_mask": torch.as_tensor(
                self.input_mask, dtype=torch.float32, device=device
            ),
            "targets": torch.as_tensor(self.targets, device=device),
            "target_mask": torch.as_tensor(
                self.target_mask, dtype=torch.float32, device=device
            ),
            "reset_mask": torch.as_tensor(
                self.reset_mask, dtype=torch.bool, device=device
            ),
        }


@dataclass(frozen=True)
class MultiDatasetBatch:
    """A grouped optimizer-step payload made of heterogeneous microbatches."""

    microbatches: tuple[TemporalTaskBatch, ...]

    def __post_init__(self) -> None:
        items = tuple(self.microbatches)
        if not items or any(not isinstance(item, TemporalTaskBatch) for item in items):
            raise ValueError("a multi-dataset batch needs TemporalTaskBatch items")
        keys = [item.loss_key for item in items]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate dataset/task microbatches are not allowed")
        object.__setattr__(self, "microbatches", items)

    @property
    def dataset_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.dataset_id for item in self.microbatches))

    def normalized_loss_weights(
        self,
        *,
        dataset_weights: Mapping[str, float] | None = None,
        task_weights: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Balance datasets by default, then apply optional task importance.

        Dividing by the number of active tasks for each dataset prevents a
        dataset with more heads from receiving a larger default update.
        """

        dataset_weights = {} if dataset_weights is None else dataset_weights
        task_weights = {} if task_weights is None else task_weights
        if not isinstance(dataset_weights, Mapping) or not isinstance(task_weights, Mapping):
            raise ValueError("dataset and task weights must be mappings")

        known_datasets = set(self.dataset_ids)
        known_tasks = {item.task for item in self.microbatches}
        unknown_datasets = set(dataset_weights).difference(known_datasets)
        unknown_tasks = set(task_weights).difference(known_tasks)
        if unknown_datasets or unknown_tasks:
            raise ValueError(
                "weights reference inactive datasets or tasks: "
                f"datasets={sorted(unknown_datasets)}, tasks={sorted(unknown_tasks)}"
            )

        def checked(value: object) -> float:
            if isinstance(value, (bool, np.bool_)):
                raise ValueError("weights must be non-negative finite numbers")
            try:
                result = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("weights must be non-negative finite numbers") from exc
            if not math.isfinite(result) or result < 0:
                raise ValueError("weights must be non-negative finite numbers")
            return result

        active_task_counts = {
            dataset_id: sum(
                item.dataset_id == dataset_id for item in self.microbatches
            )
            for dataset_id in self.dataset_ids
        }
        raw = {
            item.loss_key: checked(dataset_weights.get(item.dataset_id, 1.0))
            * checked(task_weights.get(item.task, 1.0))
            / active_task_counts[item.dataset_id]
            for item in self.microbatches
        }
        denominator = sum(raw.values())
        if denominator <= 0:
            raise ValueError("at least one combined loss weight must be positive")
        return {key: value / denominator for key, value in raw.items()}


__all__ = ["MultiDatasetBatch", "TemporalTaskBatch"]
