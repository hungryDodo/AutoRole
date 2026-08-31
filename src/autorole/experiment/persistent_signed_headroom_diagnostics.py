"""Authority-gated privileged diagnostics for the signed train experiment."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from autorole.experiment.persistent_signed_headroom_contract import (
    SignedHeadroomContract,
)
from autorole.experiment.persistent_signed_headroom_episode import (
    ReleasedSignedEvaluation,
)
from autorole.experiment.persistent_signed_headroom_evaluation import (
    TaskLoss,
    _require_contract_environment,
    _task_loss,
)


@dataclass(frozen=True)
class PrivilegedDiagnosticResult:
    case_id: str
    case_roster: str
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    arm: str
    admission_eligible: bool
    telemetry_accounted: bool
    source_paid_arm: str
    task: TaskLoss

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.case_roster != "admission"
            or any(type(value) is not str or len(value) != 64 for value in (
                self.contract_config_sha256,
                self.environment_sha256,
                self.episode_spec_sha256,
            ))
            or self.arm != "causal_global_union"
            or self.admission_eligible
            or self.telemetry_accounted
        ):
            raise ValueError("privileged union must remain telemetry-free and ineligible")


@dataclass(frozen=True)
class FutureAwareDiagnosticResult:
    case_id: str
    case_roster: str
    contract_config_sha256: str
    environment_sha256: str
    episode_spec_sha256: str
    arm: str
    admission_eligible: bool
    telemetry_accounted: bool
    noncausal: bool
    task: TaskLoss

    def __post_init__(self) -> None:
        if (
            not self.case_id
            or self.case_roster != "admission"
            or any(type(value) is not str or len(value) != 64 for value in (
                self.contract_config_sha256,
                self.environment_sha256,
                self.episode_spec_sha256,
            ))
            or self.arm != "future_aware_global"
            or self.admission_eligible
            or self.telemetry_accounted
            or not self.noncausal
        ):
            raise ValueError("future-aware diagnostic must remain noncausal and ineligible")


def _diagnostic_provenance(
    contract: SignedHeadroomContract,
    released: ReleasedSignedEvaluation,
) -> dict[str, str]:
    environment = released.environment_manifest
    try:
        case_roster = environment["case_roster"]
        spec = environment["episode"]["spec"]
    except (KeyError, TypeError) as error:
        raise ValueError("diagnostic environment lacks episode provenance") from error
    if case_roster != "admission" or not isinstance(spec, dict):
        raise ValueError("diagnostics are restricted to the admission roster")
    canonical = json.dumps(
        spec, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return {
        "case_roster": case_roster,
        "contract_config_sha256": contract.config_sha256,
        "environment_sha256": released.environment_sha256,
        "episode_spec_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def evaluate_privileged_union(
    contract: SignedHeadroomContract,
    released: ReleasedSignedEvaluation,
    *,
    source_paid_arm: str,
) -> PrivilegedDiagnosticResult:
    contract.require_actual_authority()
    if type(released) is not ReleasedSignedEvaluation:
        raise TypeError("privileged diagnostic requires scientific released truth")
    source = contract.arm(source_paid_arm)
    if not source.telemetry_accounted or source.gate_role == "diagnostic":
        raise ValueError("privileged union source must be a paid arm")
    _require_contract_environment(contract, source, released)
    provenance = _diagnostic_provenance(contract, released)
    held = np.zeros(released.task_tape.values_q7.shape[1], dtype=np.int16)
    rows = []
    for result in released.results:
        for node, context in enumerate(result.post_sense):
            sample = context.observation.current_sample_q7
            if sample is not None:
                held[node] = sample
        rows.append(held.copy())
    return PrivilegedDiagnosticResult(
        case_id=released.case_id,
        arm="causal_global_union",
        admission_eligible=False,
        telemetry_accounted=False,
        source_paid_arm=source_paid_arm,
        task=_task_loss(np.asarray(rows), released),
        **provenance,
    )


def evaluate_future_aware(
    contract: SignedHeadroomContract,
    released: ReleasedSignedEvaluation,
) -> FutureAwareDiagnosticResult:
    contract.require_actual_authority()
    if type(released) is not ReleasedSignedEvaluation:
        raise TypeError("future-aware diagnostic requires scientific released truth")
    _require_contract_environment(
        contract, contract.arm("paid_h3_persistent"), released
    )
    provenance = _diagnostic_provenance(contract, released)
    denominator = int(released.task_tape.values_q7.size)
    return FutureAwareDiagnosticResult(
        case_id=released.case_id,
        arm="future_aware_global",
        admission_eligible=False,
        telemetry_accounted=False,
        noncausal=True,
        task=TaskLoss(0.0, denominator, 0.0),
        **provenance,
    )


__all__ = [
    "FutureAwareDiagnosticResult", "PrivilegedDiagnosticResult",
    "evaluate_future_aware", "evaluate_privileged_union",
]
