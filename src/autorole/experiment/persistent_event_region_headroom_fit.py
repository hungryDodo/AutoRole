"""Fit/tune-only parameter selection and immutable issuance capability."""

from __future__ import annotations

from dataclasses import dataclass
import math
import weakref

import numpy as np

from autorole.experiment.persistent_event_region_headroom import (
    EventHeadroomContract,
    build_case_runtime,
)


@dataclass(frozen=True)
class FittedReference:
    contract_sha256: str
    fit_case_ids: tuple[str, ...]
    tune_case_ids: tuple[str, ...]
    threshold_q7: int
    static_reporters: tuple[int, ...]
    fit_tape_sha256: tuple[str, ...]
    tune_tape_sha256: tuple[str, ...]

    def actor_parameters(self) -> tuple[int, tuple[int, ...]]:
        return self.threshold_q7, self.static_reporters


_ISSUED_FITS: weakref.WeakValueDictionary[int, FittedReference] = (
    weakref.WeakValueDictionary()
)


def fit_reference(contract: EventHeadroomContract) -> FittedReference:
    """Fit only declared fit/tune tapes; never construct admission cases."""

    contract.require_actual_authority()
    fit = tuple(build_case_runtime(contract, case) for case in contract.fit_cases)
    tune = tuple(build_case_runtime(contract, case) for case in contract.tune_cases)
    node_scores = np.zeros(20, dtype=np.float64)
    for runtime in fit:
        node_scores += np.mean(runtime.task_tape.signal, axis=0)
    reporters = tuple(
        int(node) for node in sorted(
            range(20), key=lambda node: (-node_scores[node], node)
        )[:5]
    )
    best = None
    for threshold in (16, 32, 48, 64):
        loss = math.fsum(
            float(np.mean(
                ((runtime.task_tape.signal_q7 >= threshold)
                 != runtime.task_tape.event_region).astype(np.float64)
            )) for runtime in tune
        )
        candidate = (loss, threshold)
        best = candidate if best is None or candidate < best else best
    assert best is not None
    fitted = FittedReference(
        contract_sha256=contract.document_sha256,
        fit_case_ids=tuple(case.case_id for case in contract.fit_cases),
        tune_case_ids=tuple(case.case_id for case in contract.tune_cases),
        threshold_q7=best[1], static_reporters=reporters,
        fit_tape_sha256=tuple(row.task_tape.tape_sha256 for row in fit),
        tune_tape_sha256=tuple(row.task_tape.tape_sha256 for row in tune),
    )
    _ISSUED_FITS[id(fitted)] = fitted
    return fitted


def validate_fitted_reference(
    contract: EventHeadroomContract, fitted: FittedReference,
) -> None:
    tape_shas = () if not isinstance(fitted, FittedReference) else (
        *fitted.fit_tape_sha256, *fitted.tune_tape_sha256,
    )
    if (
        not isinstance(fitted, FittedReference)
        or _ISSUED_FITS.get(id(fitted)) is not fitted
        or fitted.contract_sha256 != contract.document_sha256
        or fitted.fit_case_ids != tuple(case.case_id for case in contract.fit_cases)
        or fitted.tune_case_ids != tuple(case.case_id for case in contract.tune_cases)
        or fitted.threshold_q7 not in (16, 32, 48, 64)
        or len(fitted.static_reporters) != 5
        or len(set(fitted.static_reporters)) != 5
        or any(type(node) is not int or not 0 <= node < 20 for node in fitted.static_reporters)
        or len(fitted.fit_tape_sha256) != 4 or len(fitted.tune_tape_sha256) != 2
        or any(
            type(value) is not str or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in tape_shas
        )
    ):
        raise ValueError(
            "fitted reference is not the exact fit_reference-issued contract capability"
        )


__all__ = ["FittedReference", "fit_reference", "validate_fitted_reference"]
