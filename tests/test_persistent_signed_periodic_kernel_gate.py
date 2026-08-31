from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_headroom_evaluation import (
    LatencyResult,
    RealizedWork,
    RequestedWork,
    TaskLoss,
    TransportWork,
)
from autorole.experiment.persistent_signed_kernel_filter_evaluation import (
    KERNEL_ARM,
    KernelArmResult,
    KernelPrimitiveWork,
    _padding_checksum,
)
from autorole.experiment.persistent_signed_periodic_kernel_contract import (
    load_periodic_kernel_contract,
)
from autorole.experiment.persistent_signed_periodic_kernel_gate import (
    LegalRepairRatios,
    PeriodicKernelCase,
    PeriodicKernelGate,
    _dominates,
    _legal_repair,
    _metric_map,
    _same_trace,
    evaluate_periodic_kernel_gate,
)
from autorole.experiment.persistent_signed_spatial_sketch_prediction import (
    SpatialPredictionAvailability,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_periodic_kernel_pareto_train_v1.json"
SHA = "1" * 64


def _availability(age: int = 1) -> SpatialPredictionAvailability:
    ages = (age,) * 64
    return SpatialPredictionAvailability(64, 64, 0, (), ages, age, 0.0)


def _row(
    arm: str,
    mse: float,
    *,
    sensing: int = 50,
    listening: int = 50,
    transport: int = 50,
    age: int = 1,
    trace_sha: str = SHA,
) -> KernelArmResult:
    requested = RequestedWork(
        sensing_ops=sensing,
        compute_units=50,
        radio_listen_us=listening,
        origin_payload_bytes=50,
        relay_logical_payload_byte_hops=50,
        planned_frame_byte_hops=50,
    )
    realized = RealizedWork(
        sensing_ops=sensing,
        compute_units=50,
        radio_listen_us=listening,
        origin_payload_bytes=50,
        relay_logical_payload_byte_hops=50,
    )
    physical = TransportWork(
        tx_frame_bytes=transport,
        rx_frame_bytes=transport,
        tx_airtime_us=transport,
        rx_airtime_us=transport,
        idle_listen_us=listening,
        retry_attempts=1,
    )
    static = (1, 2, 3, 4) if arm == "fit_grid_static_reporters_same_cut" else None
    return KernelArmResult(
        case_id="screen_0",
        case_roster="tune",
        arm=arm,
        candidate_name="gaussian_sigma12m_q12" if arm == KERNEL_ARM else None,
        static_reporters=static,
        contract_config_sha256=SHA,
        environment_sha256=SHA,
        episode_spec_sha256=SHA,
        action_trace_sha256=trace_sha,
        trace_binding_sha256=trace_sha,
        tree_sha256=SHA,
        decoder_sha256=SHA,
        prediction_availability=_availability(age),
        task=TaskLoss(mse * 1280, 1280, mse),
        requested=requested,
        realized=realized,
        transport=physical,
        latency=LatencyResult(1, 0, (1,), 1, 0.0),
        primitive=KernelPrimitiveWork(
            0, 0, 100, 100, _padding_checksum(100)
        ),
        physical_feasible=True,
    )


def test_same_trace_requires_every_action_and_work_layer_equal() -> None:
    control = _row("periodic_round_robin_same_cut", 1.0)
    candidate = _row(KERNEL_ARM, 0.7)
    assert _same_trace(candidate, control)
    assert not _same_trace(
        replace(
            candidate,
            transport=replace(
                candidate.transport,
                tx_frame_bytes=candidate.transport.tx_frame_bytes + 1,
            ),
        ),
        control,
    )
    assert not _same_trace(
        replace(candidate, action_trace_sha256="2" * 64), control
    )


def test_pareto_dominance_uses_task_and_every_work_axis() -> None:
    candidate = _row(KERNEL_ARM, 0.7)
    worse_task = _row("periodic_round_robin_same_cut", 1.0)
    better_everywhere = _row(
        "matched_direct_same_cut", 0.6, sensing=40, listening=40, transport=40
    )
    tradeoff = _row(
        "matched_direct_same_cut", 0.6, sensing=60, listening=40, transport=40
    )
    assert not _dominates(_metric_map(worse_task), _metric_map(candidate))
    assert _dominates(_metric_map(better_everywhere), _metric_map(candidate))
    assert not _dominates(_metric_map(tradeoff), _metric_map(candidate))


def test_aggregate_legal_repair_locks_sensing_listening_and_age() -> None:
    candidates = tuple(
        replace(_row(KERNEL_ARM, 0.7), case_id=f"screen_{index}")
        for index in range(6)
    )
    legal = tuple(
        replace(
            _row(
                "legal_local_delta_age_same_cut",
                0.9,
                sensing=100,
                listening=100,
                transport=20,
                age=2,
            ),
            case_id=f"screen_{index}",
        )
        for index in range(6)
    )
    repair = _legal_repair(candidates, legal)
    assert repair.passed
    assert repair.requested_sensing == 0.5
    assert repair.idle_listening == 0.5
    failed = _legal_repair(
        tuple(replace(row, prediction_availability=_availability(3)) for row in candidates),
        legal,
    )
    assert not failed.passed


def test_gate_type_requires_five_cases_aggregate_gain_and_repair() -> None:
    candidate_mses = tuple(0.7 if index < 5 else 0.9 for index in range(6))
    cases = tuple(
        PeriodicKernelCase(
            f"screen_{index}",
            "periodic_round_robin_same_cut",
            1.0,
            1.0,
            candidate_mse,
            1.0 - candidate_mse,
            1.0 - candidate_mse,
            True,
            index < 5,
        )
        for index, candidate_mse in enumerate(candidate_mses)
    )
    repair = LegalRepairRatios(0.5, 0.5, 0.5, 0.5, 0.5, 2, 3, True)
    gate = PeriodicKernelGate(
        "PASS_PERIODIC_KERNEL_PARETO_HEADROOM",
        (1, 2, 3, 4),
        cases,
        5,
        sum(candidate_mses) / 6,
        1.0,
        1.0,
        1.0 - sum(candidate_mses) / 6,
        1.0 - sum(candidate_mses) / 6,
        True,
        repair,
    )
    assert gate.decision.startswith("PASS")
    with pytest.raises(ValueError, match="decision differs"):
        replace(
            gate,
            aggregate_legal_repair=replace(repair, idle_listening=0.7, passed=False),
        )


def test_pending_gate_rejects_before_any_row_validation() -> None:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update({
        "screen_review_status": "pending",
        "screen_authorized": False,
    })
    contract = load_periodic_kernel_contract(
        CONFIG, snapshot_bytes=json.dumps(document).encode("utf-8")
    )
    with pytest.raises(RuntimeError, match="requires go/true"):
        evaluate_periodic_kernel_gate(
            contract,
            (),
            (),
            selected_static_reporters=(1, 2, 3, 4),
        )


def test_canonical_go_loads_only_through_paired_authority() -> None:
    contract = load_periodic_kernel_contract(CONFIG)
    assert contract.execution.tune_actual_authorized
