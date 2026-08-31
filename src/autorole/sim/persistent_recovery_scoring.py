"""Full-roster task-quality recovery delays for persistent fault intervals."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math

import numpy as np

from autorole.sim.persistent_fault_tapes import PersistentFaultTape
from autorole.sim.persistent_link_tapes import PersistentLinkAvailabilityTape


@dataclass(frozen=True)
class RecoveryScoringSpec:
    baseline_steps: int = 3
    evaluation_tail_steps: int = 4
    required_consecutive_steps: int = 2
    tolerance_fraction: float = 0.10
    tolerance_absolute: float = 1.0e-9

    def __post_init__(self) -> None:
        for name in (
            "baseline_steps", "evaluation_tail_steps", "required_consecutive_steps"
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.required_consecutive_steps > self.evaluation_tail_steps:
            raise ValueError("required consecutive steps cannot exceed the tail")
        for name in ("tolerance_fraction", "tolerance_absolute"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)


def _loss_array(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(result).all() or np.any(result < 0.0):
        raise ValueError(f"{name} must contain finite non-negative losses")
    return result


def _intervals(active: np.ndarray) -> tuple[tuple[int, int], ...]:
    indices = np.flatnonzero(active)
    if indices.size == 0:
        return ()
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    groups = np.split(indices, breaks)
    return tuple((int(group[0]), int(group[-1]) + 1) for group in groups)


def _recovery_row(
    *,
    kind: str,
    entity: str,
    start: int,
    stop: int,
    loss: np.ndarray,
    spec: RecoveryScoringSpec,
) -> dict[str, object]:
    baseline_start = max(0, start - spec.baseline_steps)
    baseline_values = loss[baseline_start:start]
    if baseline_values.size == 0:
        raise ValueError("fault interval has no causal pre-fault baseline")
    baseline = float(np.mean(baseline_values))
    threshold = baseline * (1.0 + spec.tolerance_fraction) + spec.tolerance_absolute
    tail_stop = stop + spec.evaluation_tail_steps
    if tail_stop > loss.shape[0]:
        raise ValueError("fault interval does not leave the required recovery tail")
    first_recovered: int | None = None
    last_start = tail_stop - spec.required_consecutive_steps
    for candidate in range(stop, last_start + 1):
        if np.all(
            loss[candidate : candidate + spec.required_consecutive_steps]
            <= threshold
        ):
            first_recovered = candidate
            break
    censored = first_recovered is None
    delay = (
        spec.evaluation_tail_steps + 1
        if censored
        else int(first_recovered - stop)
    )
    return {
        "fault_kind": kind,
        "entity": entity,
        "fault_start_step": start,
        "fault_stop_step_exclusive": stop,
        "baseline_start_step": baseline_start,
        "baseline_loss": baseline,
        "recovery_threshold": threshold,
        "recovery_delay_steps": delay,
        "censored": censored,
        "first_recovered_step": first_recovered,
    }


def score_task_quality_recovery(
    per_node_step_loss: np.ndarray,
    global_step_loss: np.ndarray,
    fault_tape: PersistentFaultTape,
    link_tape: PersistentLinkAvailabilityTape,
    *,
    spec: RecoveryScoringSpec | None = None,
) -> dict[str, object]:
    """Return one recovery row for every applied sensor/node/link interval.

    Sensor and node intervals use the affected node's full task-loss series.
    Link intervals use the full-task global loss. An interval that does not
    recover within the fixed tail remains in the result with delay ``tail + 1``.
    """

    if not isinstance(fault_tape, PersistentFaultTape):
        raise TypeError("fault_tape must be PersistentFaultTape")
    if not isinstance(link_tape, PersistentLinkAvailabilityTape):
        raise TypeError("link_tape must be PersistentLinkAvailabilityTape")
    scoring = spec or RecoveryScoringSpec()
    steps, nodes = fault_tape.sensor_fault.shape
    if (
        link_tape.spec.steps != steps
        or fault_tape.coordinate_sha256 != link_tape.coordinate_sha256
    ):
        raise ValueError("fault and link tapes must share steps and physical world")
    if scoring.evaluation_tail_steps > min(
        fault_tape.spec.recovery_tail_steps,
        link_tape.spec.recovery_tail_steps,
    ):
        raise ValueError("scoring tail exceeds a tape recovery guarantee")
    node_loss = _loss_array(
        per_node_step_loss, (steps, nodes), "per_node_step_loss"
    )
    global_loss = _loss_array(global_step_loss, (steps,), "global_step_loss")

    rows: list[dict[str, object]] = []
    for kind, truth in (
        ("sensor", fault_tape.sensor_fault),
        ("node", fault_tape.node_fault),
    ):
        for node in range(nodes):
            for start, stop in _intervals(truth[:, node]):
                rows.append(_recovery_row(
                    kind=kind,
                    entity=f"node:{node}",
                    start=start,
                    stop=stop,
                    loss=node_loss[:, node],
                    spec=scoring,
                ))
    for edge_index, (left, right) in enumerate(link_tape.edge_endpoints):
        for start, stop in _intervals(~link_tape.link_available[:, edge_index]):
            rows.append(_recovery_row(
                kind="link",
                entity=f"edge:{int(left)}-{int(right)}",
                start=start,
                stop=stop,
                loss=global_loss,
                spec=scoring,
            ))
    rows.sort(key=lambda row: (
        row["fault_start_step"], row["fault_kind"], row["entity"]
    ))
    delays = [int(row["recovery_delay_steps"]) for row in rows]
    result = {
        "schema": "autorole.persistent-task-quality-recovery.v1",
        "fault_tape_sha256": fault_tape.tape_sha256,
        "link_tape_sha256": link_tape.tape_sha256,
        "spec": {
            name: getattr(scoring, name) for name in scoring.__dataclass_fields__
        },
        "interval_count": len(rows),
        "censored_count": sum(bool(row["censored"]) for row in rows),
        "mean_recovery_delay_steps": (
            None if not rows else float(np.mean(delays))
        ),
        "maximum_recovery_delay_steps": None if not rows else max(delays),
        "intervals": rows,
    }
    json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return result


__all__ = ["RecoveryScoringSpec", "score_task_quality_recovery"]
