"""Hard-separated observability ceilings for event-region headroom."""

from __future__ import annotations

from dataclasses import dataclass, field
import json

from autorole.experiment.persistent_event_region_headroom import (
    FUTURE_ARM,
    PRIVILEGED_ARM,
    EventHeadroomContract,
    TrainCase,
)
from autorole.experiment.persistent_event_region_headroom_episode import (
    build_event_handles,
)
from autorole.experiment.persistent_event_region_headroom_evaluation import (
    score_future_truth_ceiling,
)


@dataclass(frozen=True)
class CausalGlobalDiagnostic:
    """Free same-cut union result; structurally has no admission work fields."""

    case_id: str
    score: dict[str, object]
    arm: str = field(init=False, default=PRIVILEGED_ARM)
    noncausal: bool = field(init=False, default=False)
    admission_eligible: bool = field(init=False, default=False)
    telemetry_accounted: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        _validate_diagnostic(self.case_id, self.score)


@dataclass(frozen=True)
class FutureAwareDiagnostic:
    """Full task-truth ceiling; structurally has no admission work fields."""

    case_id: str
    score: dict[str, object]
    arm: str = field(init=False, default=FUTURE_ARM)
    noncausal: bool = field(init=False, default=True)
    admission_eligible: bool = field(init=False, default=False)
    telemetry_accounted: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        _validate_diagnostic(self.case_id, self.score)


def _validate_diagnostic(case_id: str, score: dict[str, object]) -> None:
    if not case_id.startswith("admission_") or not isinstance(score, dict):
        raise ValueError("diagnostics require one admission case and score document")
    json.dumps(score, sort_keys=True, allow_nan=False)


def run_future_aware_global(
    contract: EventHeadroomContract, case: TrainCase,
) -> FutureAwareDiagnostic:
    """Score full event truth as a noncausal task-observability ceiling."""

    contract.require_actual_authority()
    if case.split != "admission":
        raise ValueError("future-aware diagnostic is admission-case only")
    _, evaluator = build_event_handles(contract, case)
    released = evaluator.release_future_truth_ceiling()
    score = score_future_truth_ceiling(contract, released)
    return FutureAwareDiagnostic(case.case_id, score)


__all__ = [
    "CausalGlobalDiagnostic", "FutureAwareDiagnostic", "run_future_aware_global",
]
