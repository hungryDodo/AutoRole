from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from autorole.data.intel_directed_link import (
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    tree_from_parents,
)
from autorole.data.intel_dynamic_receiver_delay import (
    RECEIPT_DELAY_STEPS,
    run_delayed_receiver_teacher,
)
from autorole.data.intel_dynamic_receiver_teacher import run_dynamic_receiver_teacher
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel


def _fixture() -> dict:
    initial = np.asarray(((1.0, 0.72, 0.43), (0.72, 1.1, 0.58), (0.43, 0.58, 0.9)))
    process = np.asarray(((0.18, 0.09, 0.04), (0.09, 0.17, 0.06), (0.04, 0.06, 0.15)))
    model = IntelEventModel(
        "identity", 0.0, 1.0, 0.77, 0.03, initial, process,
        np.asarray((0.03, 0.04, 0.05)), 0.12, 120, (100, 110),
    )
    time = np.arange(13, dtype=np.float64)
    latent = 0.35 * np.sin(time / 1.9) + 0.08 * time
    values = np.column_stack((
        latent + 0.23 * np.cos(time / 1.3),
        0.82 * latent + 0.31 * np.sin(time / 1.1) + 0.2,
        1.12 * latent - 0.09 * np.cos(time / 1.5) - 0.1,
    ))
    matrix = SelectedPrrMatrix(
        ("1", "2", "3"),
        ((None, 0.40, 0.38), (0.42, None, 0.46), (0.51, 0.53, None)),
        PUBLIC_AGGREGATE_SCOPE,
    )
    tree = tree_from_parents(matrix, "3", 0.3, 1, {"1": "3", "2": "3"})
    indices = np.arange(13, dtype=np.int64)
    patterns = ((0, 1, 2),) + tuple(
        (0, 2) if ordinal % 2 else (1, 2) for ordinal in range(1, 12)
    )
    digest = hashlib.sha256()
    steps = []
    for ordinal, selected in enumerate(patterns):
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
        steps.append(ActionStep(ordinal, ordinal, ordinal + 1, selected, (), (), ()))
    reports = sum(map(len, patterns))
    trace = ActionTrace(
        "event_r20", tuple(steps), reports, reports - len(patterns[0]),
        36, 0, 36, digest.hexdigest(),
    )
    return {
        "raw_values": values,
        "observed": np.ones_like(values, dtype=bool),
        "indices": indices,
        "model": model,
        "calibration": TriggerCalibration(
            {0.10: 1.0, 0.16: 1.0, 0.20: 1.0},
            {0.10: 0.10, 0.16: 0.16, 0.20: 0.20}, 100,
        ),
        "h12_trace": trace,
        "tree": tree,
        "node_ids": ("1", "2", "3"),
        "fit_availability": np.asarray((0.96, 0.92, 0.98)),
        "delivery_probabilities": np.asarray((0.6156, 0.7084, 1.0)),
        "expected_work_weights": np.asarray((10.0, 10.0, 0.0)),
        "outcome_namespace": "synthetic-dynamic-receiver-delay",
        "block_steps": 4,
    }


def _run(delay: int, seed: int = 7, values: np.ndarray | None = None):
    fixture = _fixture()
    if values is not None:
        fixture["raw_values"] = values
    return run_delayed_receiver_teacher(
        receipt_delay_steps=delay, transport_seed=seed, **fixture,
    )


def test_delay_one_is_bit_exact_with_existing_exact_receipt_teacher() -> None:
    fixture = _fixture()
    delayed = run_delayed_receiver_teacher(
        receipt_delay_steps=1, transport_seed=11, **fixture,
    )
    exact = run_dynamic_receiver_teacher(
        mode="exact_receipt_dynamic", transport_seed=11, **fixture,
    )

    assert delayed.source_trace == exact.source_trace
    assert delayed.stepwise_delivery_sha256 == exact.stepwise_delivery_sha256
    assert delayed.stepwise_transport_sha256 == exact.stepwise_transport_sha256
    assert delayed.network == exact.network
    assert np.array_equal(delayed.decoded.selected, exact.decoded.selected)
    assert np.allclose(delayed.decoded.predictions, exact.decoded.predictions, atol=1e-12)


@pytest.mark.parametrize("delay", RECEIPT_DELAY_STEPS)
def test_delay_curve_preserves_h12_envelope_and_exact_scoring_replay(delay: int) -> None:
    result = _run(delay)

    assert result.privileged and not result.admission_eligible
    assert not result.physical_feedback_charged
    assert result.exact_batch_replay_verified
    assert result.prediction_replay_max_abs_error <= 1.0e-9
    assert result.requested_network_reports == result.envelope_network_reports
    assert result.network["transport_key_schema"] == "edge_v2"
    for row in result.step_rows:
        assert row.revealed_through_ordinal == max(-1, row.ordinal - delay)
        assert row.envelope_nonroot == len(row.selected_nonroot)
        assert row.selected_expected_work <= row.expected_work_allowance + 1.0e-7
        visible = set(row.delivered_nonroot)
        if row.root_local_used:
            visible.add(2)
        assert visible == set(np.flatnonzero(result.decoded.selected[row.ordinal]))


def _pair_with_first_delivery_difference(delay: int):
    rows = [_run(delay, seed) for seed in range(15)]
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1:]:
            differences = [
                index for index, (a, b) in enumerate(zip(left.step_rows, right.step_rows))
                if a.delivered_nonroot != b.delivered_nonroot
            ]
            if differences:
                return left, right, differences[0]
    raise AssertionError("synthetic receipt-delay transport did not vary")


@pytest.mark.parametrize("delay", RECEIPT_DELAY_STEPS)
def test_transport_outcome_enters_actions_no_earlier_than_its_delay(delay: int) -> None:
    left, right, first_difference = _pair_with_first_delivery_difference(delay)
    untouched = min(len(left.step_rows), first_difference + delay)

    assert tuple(row.selected_order for row in left.step_rows[:untouched]) == tuple(
        row.selected_order for row in right.step_rows[:untouched]
    )


@pytest.mark.parametrize("delay", RECEIPT_DELAY_STEPS)
def test_future_values_cannot_change_earlier_delayed_actions(delay: int) -> None:
    values = _fixture()["raw_values"]
    poisoned = values.copy()
    poisoned[7:] += np.asarray((900.0, -700.0, 500.0))
    clean = _run(delay, seed=9, values=values)
    changed = _run(delay, seed=9, values=poisoned)

    assert tuple(row.selected_order for row in clean.step_rows[:7]) == tuple(
        row.selected_order for row in changed.step_rows[:7]
    )


@pytest.mark.parametrize("delay", (0, 2, 7, 9, True))
def test_unfrozen_receipt_delays_fail_closed(delay: int) -> None:
    with pytest.raises(ValueError, match="delay"):
        _run(delay)


def test_indices_remain_an_enforced_causal_cut() -> None:
    fixture = _fixture()
    fixture["indices"] = fixture["indices"] + 1
    with pytest.raises(ValueError, match="input"):
        run_delayed_receiver_teacher(
            receipt_delay_steps=4, transport_seed=7, **fixture,
        )
