"""Causal local rate control for Intel event-reporting action traces.

The hotspot is selected from a validation action trace and a public fixed route.
At execution time every limited source uses only its own token state and current
sample.  No sink state, packet outcome, or other node's current action is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Sequence

import numpy as np

from autorole.data.intel_directed_link import DirectedDataTree
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel


@dataclass(frozen=True)
class LogicalTransmitHotspot:
    node_id: str
    logical_transmit_opportunities: int
    limited_source_indices: tuple[int, ...]
    provenance: str = "validation_action_trace_and_public_fixed_tree_only"

    def __post_init__(self) -> None:
        if (
            not self.node_id
            or self.logical_transmit_opportunities <= 0
            or tuple(sorted(set(self.limited_source_indices)))
            != self.limited_source_indices
            or not self.limited_source_indices
        ):
            raise ValueError("Intel logical transmit hotspot is invalid")


@dataclass(frozen=True)
class RateControlledActionTrace:
    trace: ActionTrace
    token_rate_per_step: float
    token_capacity: int
    limited_source_indices: tuple[int, ...]
    suppressed_trigger_opportunities: int
    information_scope: str = "own_sample_own_cache_own_token_and_public_static_route"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.trace, ActionTrace)
            or self.trace.selector != "event_r20"
            or not 0.0 < self.token_rate_per_step <= 1.0
            or type(self.token_capacity) is not int
            or self.token_capacity < 1
            or tuple(sorted(set(self.limited_source_indices)))
            != self.limited_source_indices
            or self.suppressed_trigger_opportunities < 0
        ):
            raise ValueError("Intel rate-controlled action trace is invalid")


def validation_logical_transmit_hotspot(
    trace: ActionTrace,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
) -> LogicalTransmitHotspot:
    """Select the busiest non-root transmitter without transport outcomes."""

    nodes = tuple(map(str, node_ids))
    if (
        not isinstance(trace, ActionTrace)
        or not isinstance(tree, DirectedDataTree)
        or len(nodes) == 0
        or len(nodes) != len(set(nodes))
        or set(nodes) != set(tree.matrix.node_ids)
        or any(node < 0 or node >= len(nodes) for step in trace.steps for node in step.selected)
    ):
        raise ValueError("Intel hotspot inputs are invalid")
    loads = {node: 0 for node in nodes if node != tree.root}
    for step in trace.steps:
        for index in step.selected:
            source = nodes[index]
            if source == tree.root:
                continue
            for transmitter in tree.path_for(source).nodes[:-1]:
                loads[transmitter] += 1
    order = {node: index for index, node in enumerate(nodes)}
    hotspot, count = min(loads.items(), key=lambda row: (-row[1], order[row[0]]))
    limited = tuple(
        index
        for index, source in enumerate(nodes)
        if source != tree.root and hotspot in tree.path_for(source).nodes[:-1]
    )
    return LogicalTransmitHotspot(hotspot, count, limited)


def _ordered_indices(indices: Iterable[int], length: int) -> np.ndarray:
    ordered = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    if (
        len(ordered) < 3
        or ordered[0] < 0
        or ordered[-1] >= length
        or np.any(ordered[1:] != ordered[:-1] + 1)
    ):
        raise ValueError("Intel rate-control interval must be one contiguous slice")
    return ordered


def build_token_bucket_event_trace(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    *,
    limited_source_indices: Sequence[int],
    token_rate_per_step: float = 0.20,
    token_capacity: int = 2,
) -> RateControlledActionTrace:
    """Build an event-r20 trace with independent per-source token buckets."""

    values = np.asarray(normalized, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    limited_tuple = tuple(sorted(set(map(int, limited_source_indices))))
    if (
        values.ndim != 2
        or mask.shape != values.shape
        or values.shape[1] != model.node_count
        or type(token_capacity) is not int
        or token_capacity < 1
        or isinstance(token_rate_per_step, bool)
        or not math.isfinite(float(token_rate_per_step))
        or not 0.0 < float(token_rate_per_step) <= 1.0
        or any(node < 0 or node >= model.node_count for node in limited_tuple)
    ):
        raise ValueError("Intel token-bucket action input is invalid")
    ordered = _ordered_indices(indices, len(values))
    limited = np.zeros(model.node_count, dtype=bool)
    limited[np.asarray(limited_tuple, dtype=np.int64)] = True
    tokens = np.full(model.node_count, float(token_capacity), dtype=np.float64)
    cache = np.full(model.node_count, np.nan)
    last_report = np.full(model.node_count, -1, dtype=np.int64)
    threshold = float(calibration.thresholds[0.20])
    digest = hashlib.sha256()
    steps: list[ActionStep] = []
    reports = sensing = statuses = suppressed = first_reports = 0
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        statuses += int((~current_mask).sum())
        if ordinal == 0:
            selected_mask = current_mask.copy()
            first_reports = int(selected_mask.sum())
        else:
            tokens[limited] = np.minimum(
                float(token_capacity), tokens[limited] + float(token_rate_per_step)
            )
            age = ordinal - last_report
            known = current_mask & np.isfinite(cache)
            center = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
            score = np.full(model.node_count, np.inf)
            score[known] = (
                (values[current_step, known] - center[known]) ** 2
                / model.local_residual_variance
            )
            triggered = current_mask & (~known | (score >= threshold))
            available = ~limited | (tokens >= 1.0 - 1.0e-12)
            selected_mask = triggered & available
            suppressed += int(np.sum(triggered & ~available))
        selected = tuple(map(int, np.flatnonzero(selected_mask)))
        selected_array = np.asarray(selected, dtype=np.int64)
        limited_selected = selected_array[limited[selected_array]]
        if len(limited_selected):
            tokens[limited_selected] -= 1.0
            if np.any(tokens[limited_selected] < -1.0e-9):
                raise AssertionError("Intel token bucket overspent")
        known_after_filter = current_mask & np.isfinite(cache)
        silent = tuple(map(int, np.flatnonzero(known_after_filter & ~selected_mask)))
        if silent:
            silent_array = np.asarray(silent, dtype=np.int64)
            age = ordinal - last_report[silent_array]
            centers = tuple(map(float, model.local_center(cache[silent_array], age)))
            noise = tuple(map(
                float,
                model.measurement_variance[silent_array]
                + threshold * model.local_residual_variance / 3.0,
            ))
        else:
            centers, noise = (), ()
        cache[selected_array] = values[current_step, selected_array]
        last_report[selected_array] = ordinal
        reports += len(selected)
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
        steps.append(ActionStep(
            ordinal, int(current_step), int(target_step), selected, silent, centers, noise
        ))
    trace = ActionTrace(
        "event_r20", tuple(steps), reports, reports - first_reports,
        sensing, statuses, 0, digest.hexdigest(),
    )
    return RateControlledActionTrace(
        trace, float(token_rate_per_step), token_capacity, limited_tuple, suppressed
    )


__all__ = [
    "LogicalTransmitHotspot",
    "RateControlledActionTrace",
    "build_token_bucket_event_trace",
    "validation_logical_transmit_hotspot",
]
