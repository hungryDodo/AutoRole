from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

import autorole.data.intel_dynamic_receiver_teacher as teacher_module

from autorole.data.intel_directed_link import (
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    tree_from_parents,
)
from autorole.data.intel_dynamic_receiver_teacher import (
    TEACHER_MODES,
    _root_first,
    dynamic_receiver_marginal,
    run_dynamic_receiver_teacher,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel, kalman_update


def _model() -> IntelEventModel:
    initial = np.asarray([
        [1.00, 0.72, 0.43],
        [0.72, 1.10, 0.58],
        [0.43, 0.58, 0.90],
    ])
    process = np.asarray([
        [0.18, 0.09, 0.04],
        [0.09, 0.17, 0.06],
        [0.04, 0.06, 0.15],
    ])
    return IntelEventModel(
        "identity", 0.0, 1.0, 0.77, 0.03, initial, process,
        np.asarray((0.03, 0.04, 0.05)), 0.12, 120, (100, 110),
    )


def _h12() -> tuple[np.ndarray, ActionTrace]:
    indices = np.arange(10, dtype=np.int64)
    patterns = ((0, 1, 2),) + tuple(
        (0, 2) if ordinal % 2 else (1, 2) for ordinal in range(1, 9)
    )
    digest = hashlib.sha256()
    steps = []
    for ordinal, selected in enumerate(patterns):
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
        steps.append(ActionStep(ordinal, ordinal, ordinal + 1, selected, (), (), ()))
    reports = sum(map(len, patterns))
    return indices, ActionTrace(
        "event_r20", tuple(steps), reports, reports - len(patterns[0]),
        27, 0, 27, digest.hexdigest(),
    )


def _fixture() -> dict:
    time = np.arange(10, dtype=np.float64)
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
    indices, trace = _h12()
    return {
        "raw_values": values,
        "observed": np.ones_like(values, dtype=bool),
        "indices": indices,
        "model": _model(),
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
        "outcome_namespace": "synthetic-dynamic-receiver-teacher",
        "block_steps": 4,
    }


def _run(mode: str, seed: int = 7, values: np.ndarray | None = None):
    fixture = _fixture()
    if values is not None:
        fixture["raw_values"] = values
    return run_dynamic_receiver_teacher(mode=mode, transport_seed=seed, **fixture)


def test_dynamic_marginal_matches_frozen_formula() -> None:
    model = _model()
    mean = np.asarray((0.2, -0.1, 0.4))
    current = np.asarray((0.9, 0.3, -0.2))
    covariance = model.initial_covariance.copy()
    node, probability = 1, 0.63
    column = covariance[:, node]
    denominator = covariance[node, node] + model.measurement_variance[node]
    gain = column / denominator
    expected = probability * model.alpha**2 * (
        (current[node] - mean[node]) ** 2 * float(gain @ gain)
        + float(column @ column) / denominator
    )

    assert dynamic_receiver_marginal(
        mean, covariance, current, node, model, probability,
    ) == pytest.approx(expected)


def test_root_is_assimilated_before_scoring_and_is_free_local_input() -> None:
    model = _model()
    mean = np.zeros(3)
    covariance = model.initial_covariance.copy()
    values = np.asarray((0.4, -0.2, 1.3))
    mask = np.ones(3, dtype=bool)
    got_mean, got_covariance, used = _root_first(
        mean, covariance, values, mask, 2, model,
    )
    expected_mean, expected_covariance = kalman_update(
        mean, covariance, np.asarray((2,)), np.asarray((1.3,)),
        model.measurement_variance[[2]],
    )
    result = _run("modeled_no_feedback_dynamic")

    assert used
    assert np.allclose(got_mean, expected_mean)
    assert np.allclose(got_covariance, expected_covariance)
    assert all(row.root_local_used for row in result.step_rows)
    assert all(2 in step.selected for step in result.source_trace.steps)
    assert result.requested_network_reports == result.envelope_network_reports
    assert result.network["root_local_report_uses"] == len(result.step_rows)


@pytest.mark.parametrize("mode", TEACHER_MODES)
def test_teacher_matches_h12_count_work_and_exact_batch_replay(mode: str) -> None:
    result = _run(mode)

    assert result.privileged and not result.admission_eligible
    assert result.exact_batch_replay_verified
    assert result.stepwise_delivery_sha == result.stepwise_delivery_sha256
    assert len(result.stepwise_delivery_sha256) == 64
    assert len(result.stepwise_transport_sha256) == 64
    assert all(len(row.transport_sha256) == 64 for row in result.step_rows)
    assert result.decoded.decoder == "full_received"
    assert result.network["transport_key_schema"] == "edge_v2"
    assert result.network["requested_network_reports"] == result.requested_network_reports
    assert result.expected_path_work <= result.envelope_expected_path_work + 1.0e-7
    for row in result.step_rows:
        assert row.envelope_nonroot == len(row.selected_nonroot)
        assert set(row.delivered_nonroot) <= set(row.selected_nonroot)
        assert row.selected_expected_work <= row.expected_work_allowance + 1.0e-7
        delivered = set(row.delivered_nonroot)
        if row.root_local_used:
            delivered.add(2)
        assert delivered == set(np.flatnonzero(result.decoded.selected[row.ordinal]))
    if mode == "modeled_no_feedback_dynamic":
        assert result.prediction_replay_max_abs_error is None
    else:
        assert result.prediction_replay_max_abs_error is not None
        assert result.prediction_replay_max_abs_error <= 1.0e-9


def _seed_pair_with_delivery_difference(mode: str):
    rows = [_run(mode, seed) for seed in range(12)]
    for left_index, left in enumerate(rows):
        left_delivery = tuple(row.delivered_nonroot for row in left.step_rows)
        for right in rows[left_index + 1:]:
            right_delivery = tuple(row.delivered_nonroot for row in right.step_rows)
            if left_delivery != right_delivery:
                return left, right
    raise AssertionError("synthetic transport seeds did not vary delivery")


def test_modeled_state_never_uses_realized_transport_outcome() -> None:
    left, right = _seed_pair_with_delivery_difference("modeled_no_feedback_dynamic")

    assert left.source_trace.action_sha256 == right.source_trace.action_sha256
    assert tuple(step.selected_order for step in left.step_rows) == tuple(
        step.selected_order for step in right.step_rows
    )


@pytest.mark.parametrize("mode", ("exact_receipt_dynamic", "exact_receipt_coverage"))
def test_exact_receipt_outcome_enters_only_the_next_action_cut(mode: str) -> None:
    left, right = _seed_pair_with_delivery_difference(mode)
    first_difference = next(
        index for index, (a, b) in enumerate(zip(left.step_rows, right.step_rows))
        if a.delivered_nonroot != b.delivered_nonroot
    )

    assert tuple(row.selected_order for row in left.step_rows[:first_difference + 1]) == tuple(
        row.selected_order for row in right.step_rows[:first_difference + 1]
    )


@pytest.mark.parametrize("mode", TEACHER_MODES)
def test_future_values_cannot_change_an_earlier_action(mode: str) -> None:
    values = _fixture()["raw_values"]
    poisoned = values.copy()
    poisoned[5:] += np.asarray((900.0, -700.0, 500.0))
    clean = _run(mode, seed=9, values=values)
    changed = _run(mode, seed=9, values=poisoned)

    assert tuple(row.selected_order for row in clean.step_rows[:5]) == tuple(
        row.selected_order for row in changed.step_rows[:5]
    )


def test_indices_are_a_frozen_cut_not_an_ignored_argument() -> None:
    fixture = _fixture()
    fixture["indices"] = fixture["indices"] + 1
    with pytest.raises(ValueError, match="input"):
        run_dynamic_receiver_teacher(
            mode="modeled_no_feedback_dynamic", transport_seed=7, **fixture,
        )


def test_full_transport_replay_rejects_batch_outcome_and_accounting_poison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = teacher_module.simulate_directed_aggregate_v2

    def poisoned(tree, packets, **kwargs):
        rows = tuple(packets)
        result = original(tree, rows, **kwargs)
        if len(rows) > 3:
            outcomes = list(result.outcomes)
            outcomes[0] = replace(
                outcomes[0], completion_latency_us=outcomes[0].completion_latency_us + 1,
            )
            result = replace(
                result,
                outcomes=tuple(outcomes),
                totals=replace(result.totals, tx_bytes=result.totals.tx_bytes + 1),
            )
        return result

    monkeypatch.setattr(teacher_module, "simulate_directed_aggregate_v2", poisoned)
    with pytest.raises(AssertionError, match="transport drifted"):
        _run("exact_receipt_dynamic")


def test_exact_prediction_replay_rejects_batch_decoder_poison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = teacher_module.run_link_mechanism

    def poisoned(**kwargs):
        linked = original(**kwargs)
        predictions = linked.decoded.predictions.copy()
        predictions[0, 0] += 1.0e-4
        return replace(linked, decoded=replace(linked.decoded, predictions=predictions))

    monkeypatch.setattr(teacher_module, "run_link_mechanism", poisoned)
    with pytest.raises(AssertionError, match="prediction replay drifted"):
        _run("exact_receipt_coverage")
