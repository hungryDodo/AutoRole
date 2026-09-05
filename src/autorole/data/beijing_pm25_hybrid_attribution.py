"""Factor local sensing persistence from event-censoring and decoder effects.

The action builders are deliberately independent of transport outcomes.  A
periodic-event node reads only on its public periodic floor; a local-burst
report-all view preserves the already-frozen active roster while exposing the
cost and quality of sending every successfully sensed value.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import SharedTrigger
from autorole.data.beijing_pm25_active_access import ActiveStep
from autorole.data.beijing_pm25_event import interval_indices


ATTRIBUTION_POLICIES = (
    "periodic3_event_no_burst",
    "local_burst1_report_all",
)


@dataclass(frozen=True)
class AttributionActionTrace:
    policy: str
    kind: str
    threshold_scale: float | None
    steps: tuple[ActiveStep, ...]
    action_sha256: str
    source_action_sha256: str | None
    information_timing: str

    def __post_init__(self) -> None:
        if (
            self.policy not in ATTRIBUTION_POLICIES
            or self.kind not in ("event", "periodic")
            or len(self.steps) < 2
            or (self.kind == "event") != (self.threshold_scale is not None)
        ):
            raise ValueError("invalid Beijing hybrid-attribution action")
        if self.kind == "event":
            if self.source_action_sha256 is not None or self.threshold_scale is None:
                raise ValueError("periodic event action cannot have a source action")
            if not math.isfinite(self.threshold_scale) or self.threshold_scale <= 0:
                raise ValueError("periodic event threshold must be finite and positive")
        elif not self.source_action_sha256:
            raise ValueError("report-all view must bind its source event action")


def _digest(
    policy: str,
    kind: str,
    scale: float | None,
    source_sha256: str | None,
    steps: Sequence[ActiveStep],
) -> str:
    payload = {
        "schema": "autorole.beijing_pm25.hybrid_attribution_action.v1",
        "policy": policy,
        "kind": kind,
        "threshold_scale": scale,
        "source_action_sha256": source_sha256,
        "steps": [step.__dict__ for step in steps],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def freeze_periodic_event_actions(
    trace: BeijingPM25Trace,
    trigger: SharedTrigger,
    start: datetime,
    stop: datetime,
    *,
    threshold_scale: float,
) -> AttributionActionTrace:
    """Freeze event reporting on the same pre-current floor as periodic3."""

    if not math.isfinite(threshold_scale) or threshold_scale <= 0:
        raise ValueError("periodic event threshold must be finite and positive")
    indices = interval_indices(trace, start, stop)
    threshold = trigger.thresholds[0.25] * threshold_scale
    cache = np.full(12, np.nan)
    rows: list[ActiveStep] = []
    for position, (current_index, target_index) in enumerate(zip(indices, indices[1:])):
        active = tuple(range(12)) if position == 0 else tuple(
            node for node in range(12) if (position + node) % 4 == 0
        )
        observed, current = trace.observed[current_index], trace.values[current_index]
        available = tuple(node for node in active if observed[node])
        statuses = tuple(node for node in active if not observed[node])
        measurements: list[int] = []
        silent: list[int] = []
        for node in available:
            if position == 0 or not math.isfinite(cache[node]):
                measurements.append(node)
                continue
            center = cache[node] * trigger.weight + trigger.bias
            score = (current[node] - center) ** 2 / trigger.residual_variance
            (measurements if score >= threshold else silent).append(node)
        row = ActiveStep(
            position, int(current_index), int(target_index), active,
            tuple(measurements), statuses, tuple(silent), False,
        )
        rows.append(row)
        if measurements:
            selected = np.asarray(measurements, dtype=np.int64)
            cache[selected] = current[selected]
    frozen = tuple(rows)
    policy = "periodic3_event_no_burst"
    return AttributionActionTrace(
        policy, "event", float(threshold_scale), frozen,
        _digest(policy, "event", float(threshold_scale), None, frozen),
        None, "fixed_periodic_pre_current_roster",
    )


def freeze_report_all_view(
    trace: BeijingPM25Trace,
    source_event_action,
) -> AttributionActionTrace:
    """Preserve a local-burst active roster but report every available sample."""

    if (
        getattr(source_event_action, "policy", None) != "local_burst1"
        or getattr(source_event_action, "kind", None) != "event"
        or not getattr(source_event_action, "admission_eligible", False)
    ):
        raise ValueError("report-all attribution requires a legal local-burst1 action")
    rows = []
    for expected, source in enumerate(source_event_action.steps):
        if source.position != expected:
            raise ValueError("source local-burst action is not contiguous")
        observed = trace.observed[source.current_index]
        measurements = tuple(node for node in source.active if observed[node])
        statuses = tuple(node for node in source.active if not observed[node])
        rows.append(ActiveStep(
            source.position, source.current_index, source.target_index, source.active,
            measurements, statuses, (), source.role_update,
        ))
    frozen = tuple(rows)
    policy = "local_burst1_report_all"
    source_sha256 = str(source_event_action.action_sha256)
    return AttributionActionTrace(
        policy, "periodic", None, frozen,
        _digest(policy, "periodic", None, source_sha256, frozen),
        source_sha256, "source_event_controls_next_cut_roster_only",
    )


__all__ = [
    "ATTRIBUTION_POLICIES", "AttributionActionTrace",
    "freeze_periodic_event_actions", "freeze_report_all_view",
]
