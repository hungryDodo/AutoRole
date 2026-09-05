from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from autorole.data.intel_delivery_receipt_belief import (
    PaidReceiptTransport,
    PendingReceiptBeliefUpdate,
    application_receipt_absence_probability,
    condition_receiver_belief_on_receipt,
    validate_receipt_round_trip_bound,
)
from autorole.data.intel_directed_link import (
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    tree_from_parents,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_paid_delivery_receipt import (
    PAID_RECEIPT_MODES,
    run_paid_receipt_global_score,
)
from autorole.data.intel_receiver_belief import (
    BeliefAttempt,
    ReceiverHypothesis,
    initial_receiver_belief,
)


def _fixture() -> dict:
    initial = np.asarray(((1.0, 0.72, 0.43), (0.72, 1.1, 0.58), (0.43, 0.58, 0.9)))
    process = np.asarray(((0.18, 0.09, 0.04), (0.09, 0.17, 0.06), (0.04, 0.06, 0.15)))
    model = IntelEventModel(
        "identity", 0.0, 1.0, 0.77, 0.03, initial, process,
        np.asarray((0.03, 0.04, 0.05)), 0.12, 120, (100, 110),
    )
    time = np.arange(14, dtype=np.float64)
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
    indices = np.arange(14, dtype=np.int64)
    patterns = ((0, 1, 2),) + tuple(
        (0, 2) if ordinal % 2 else (1, 2) for ordinal in range(1, 13)
    )
    digest = hashlib.sha256()
    steps = []
    for ordinal, selected in enumerate(patterns):
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
        steps.append(ActionStep(ordinal, ordinal, ordinal + 1, selected, (), (), ()))
    reports = sum(map(len, patterns))
    trace = ActionTrace(
        "event_r20", tuple(steps), reports, reports - len(patterns[0]),
        39, 0, 39, digest.hexdigest(),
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
        "expected_work_weights": np.asarray((10.0, 10.0, 0.0)),
        "tolerance_c": 0.2,
        "outcome_namespace": "synthetic-paid-delivery-receipt",
        "block_steps": 4,
    }


def _run(mode: str, seed: int = 7, values: np.ndarray | None = None):
    fixture = _fixture()
    if values is not None:
        fixture["raw_values"] = values
    return run_paid_receipt_global_score(mode=mode, transport_seed=seed, **fixture)


def test_absent_receipt_probability_is_the_exact_bayes_event() -> None:
    assert application_receipt_absence_probability(0.6, 0.5) == pytest.approx(3.0 / 7.0)
    assert application_receipt_absence_probability(0.6, 0.0) == pytest.approx(0.6)
    assert application_receipt_absence_probability(0.0, 0.8) == 0.0
    with pytest.raises(ValueError, match="zero modeled"):
        application_receipt_absence_probability(1.0, 1.0)


def test_receipt_collapses_belief_and_absence_retains_the_two_causes() -> None:
    prior = initial_receiver_belief("bounded_mixture", 4)
    attempt = BeliefAttempt(3, 1.25, 0.6)
    arrived = condition_receiver_belief_on_receipt(PendingReceiptBeliefUpdate(
        0, prior, attempt, 0.5, True,
    ))
    absent = condition_receiver_belief_on_receipt(PendingReceiptBeliefUpdate(
        0, prior, attempt, 0.5, False,
    ))

    assert arrived.hypotheses == (ReceiverHypothesis(1.0, 3.0, 1.25),)
    assert absent.hypotheses[0].generation_ordinal == 3.0
    assert absent.hypotheses[0].mass == pytest.approx(3.0 / 7.0)
    assert absent.hypotheses[1].generation_ordinal == -1.0
    assert absent.hypotheses[1].mass == pytest.approx(4.0 / 7.0)


def test_probability_model_rejects_a_round_trip_deadline_it_censors() -> None:
    tree = _fixture()["tree"]
    with pytest.raises(ValueError, match="deadline censors"):
        validate_receipt_round_trip_bound(tree, PaidReceiptTransport(deadline_us=1))


@pytest.mark.parametrize("mode", PAID_RECEIPT_MODES)
def test_paid_receipt_arms_preserve_h12_envelope_and_exact_forward_replay(mode: str) -> None:
    result = _run(mode)

    assert result.privileged and not result.admission_eligible
    assert result.exact_forward_replay_verified
    assert result.decoded.decoder == "full_received"
    assert result.network["forward"]["transport_key_schema"] == "edge_v2"
    assert result.network["feedback"]["generated_receipts"] > 0
    assert result.network["feedback"]["source_visible_receipts"] >= 0
    assert result.network["requested_network_reports"] == (
        result.network["measurement_requested_network_reports"]
        + result.network["feedback"]["requested_packets"]
    )
    for row in result.step_rows:
        assert len(row.selected_nonroot) == len(row.envelope_nodes)
        assert row.selected_expected_work <= row.expected_work_allowance + 1.0e-7
        visible = set(row.delivered_nonroot)
        if 2 in result.source_trace.steps[row.ordinal].selected:
            visible.add(2)
        assert visible == set(np.flatnonzero(result.decoded.selected[row.ordinal]))


def _seed_pair(mode: str):
    rows = [_run(mode, seed) for seed in range(16)]
    for left_index, left in enumerate(rows):
        for right in rows[left_index + 1:]:
            differences = [
                index for index, (a, b) in enumerate(zip(left.step_rows, right.step_rows))
                if a.delivered_receipts != b.delivered_receipts
            ]
            if differences:
                return left, right, differences[0]
    raise AssertionError("synthetic paid receipts did not vary by seed")


def test_ignored_receipt_outcomes_cannot_change_actions() -> None:
    left, right, _ = _seed_pair("paid_receipt_ignored")

    assert left.source_trace.action_sha256 == right.source_trace.action_sha256
    assert tuple(row.selected_order for row in left.step_rows) == tuple(
        row.selected_order for row in right.step_rows
    )
    assert left.network["belief_updates"]["outcome_ignored"] > 0
    assert left.network["belief_updates"]["receipt_conditioned"] == 0


def test_visible_receipt_outcome_enters_no_earlier_than_the_next_cut() -> None:
    left, right, first_difference = _seed_pair("paid_receipt_visible")

    assert tuple(row.selected_order for row in left.step_rows[:first_difference + 1]) == tuple(
        row.selected_order for row in right.step_rows[:first_difference + 1]
    )
    assert left.belief_state_sha256 != right.belief_state_sha256
    assert left.network["belief_updates"]["receipt_conditioned"] > 0
    assert left.network["belief_updates"]["outcome_ignored"] == 0


def test_future_values_cannot_change_an_earlier_paid_receipt_action() -> None:
    values = _fixture()["raw_values"]
    poisoned = values.copy()
    poisoned[8:] += np.asarray((900.0, -700.0, 500.0))
    for mode in PAID_RECEIPT_MODES:
        clean = _run(mode, seed=9, values=values)
        changed = _run(mode, seed=9, values=poisoned)
        assert tuple(row.selected_order for row in clean.step_rows[:8]) == tuple(
            row.selected_order for row in changed.step_rows[:8]
        )


def test_coverage_is_a_distinct_frozen_receiver_age_objective() -> None:
    fixture = _fixture()
    material = run_paid_receipt_global_score(
        mode="paid_receipt_visible", score_objective="material",
        transport_seed=7, **fixture,
    )
    coverage = run_paid_receipt_global_score(
        mode="paid_receipt_visible", score_objective="coverage",
        transport_seed=7, **fixture,
    )
    combined = run_paid_receipt_global_score(
        mode="paid_receipt_visible", score_objective="combined_h12",
        transport_seed=7, **fixture,
    )

    assert material.score_objective == "material"
    assert coverage.score_objective == "coverage"
    assert combined.score_objective == "combined_h12"
    assert material.source_trace.action_sha256 != coverage.source_trace.action_sha256
    with pytest.raises(ValueError, match="inputs"):
        run_paid_receipt_global_score(
            mode="paid_receipt_visible", score_objective="posthoc",
            transport_seed=7, **fixture,
        )


def test_combined_maxima_are_taken_after_forward_and_feedback_sum_by_node() -> None:
    result = _run("paid_receipt_visible", seed=4)
    per_node = result.network["per_node"]
    maxima = result.network["maximum_per_node"]

    for field in ("tx_bytes", "rx_bytes", "hop_attempts", "retries"):
        assert maxima[field] == max(row[field] for row in per_node)
    assert result.network["listener_opportunity_units"] >= (
        result.network["active_frame_listener_lower_bound"]
    )


def test_accounting_uses_tree_order_when_tensor_roster_order_differs() -> None:
    fixture = _fixture()
    fixture["node_ids"] = ("2", "1", "3")
    result = run_paid_receipt_global_score(
        mode="paid_receipt_visible", transport_seed=4, **fixture,
    )

    assert tuple(row["node_id"] for row in result.network["per_node"]) == (
        fixture["tree"].matrix.node_ids
    )
    assert len(result.network["transport_action_sha256"]) == 64


def test_invalid_indices_and_unavailable_bootstrap_fail_closed() -> None:
    shifted = _fixture()
    shifted["indices"] = shifted["indices"] + 1
    with pytest.raises(ValueError, match="inputs"):
        run_paid_receipt_global_score(
            mode="paid_receipt_visible", transport_seed=7, **shifted,
        )

    missing = _fixture()
    missing["observed"] = missing["observed"].copy()
    missing["observed"][0, 0] = False
    with pytest.raises(ValueError, match="bootstrap"):
        run_paid_receipt_global_score(
            mode="paid_receipt_visible", transport_seed=7, **missing,
        )
