from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import autorole.train.opportunity_residual_gate as gate
import autorole.train.opportunity_selector_gate as base
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    WeightedRidgeModel,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import OpportunityTrainRun, RUN_NAMES
from autorole.train.opportunity_residual_model import PairBias
from autorole.train.opportunity_selector_model import BID_FEATURE_DIM, ScalarBidderModel


def _record(subject: int, run_name: str) -> OpportunityTrainRun:
    classes = ML_BOTH_ARMS_CLASS_CODES
    steps = 32 + 64 * len(classes)
    run_index = RUN_NAMES.index(run_name)
    values = np.empty((steps, 5, 13), dtype=np.float64)
    for node in range(5):
        values[:, node] = subject + node + run_index / 10 + np.arange(steps)[:, None] / steps
    labels = np.zeros(steps, dtype=np.int64)
    for index, code in enumerate(classes):
        labels[32 + 64 * index : 32 + 64 * (index + 1)] = code
    return OpportunityTrainRun(
        subject, run_name, values, np.ones_like(values), labels,
        f"{subject * 10 + run_index:064x}",
    )


def _records() -> tuple[OpportunityTrainRun, ...]:
    return tuple(_record(subject, name) for subject in (1, 2) for name in RUN_NAMES)


def _zero_decoder() -> WeightedRidgeModel:
    return WeightedRidgeModel(
        np.zeros((323, len(ML_BOTH_ARMS_CLASS_CODES))),
        322,
        ML_BOTH_ARMS_CLASS_CODES,
    )


def _losses(groups: tuple[str, ...]) -> dict[int, dict[tuple[int, int], dict[str, float]]]:
    return {
        target: {
            pair: {group: float(pair_index + target / 10) for group in groups}
            for pair_index, pair in enumerate(reporter_pairs(target))
        }
        for target in range(5)
    }


def test_bias_is_negative_ten_group_macro_and_missing_provenance_is_fatal() -> None:
    groups = tuple(f"G{i}" for i in range(10))
    losses = _losses(groups)
    bias, static = gate.pair_bias_from_group_losses(losses, groups)
    for target in range(5):
        expected = -np.arange(6, dtype=np.float64) - target / 10
        np.testing.assert_allclose(bias.values[target], expected, rtol=0, atol=1e-15)
        assert static[target] == reporter_pairs(target)[0]

    losses[0][reporter_pairs(0)[0]].pop(groups[-1])
    with pytest.raises(ValueError, match="exactly cover ten outer-fit groups"):
        gate.pair_bias_from_group_losses(losses, groups)


def test_zero_residual_exactly_reproduces_static_and_all_six_edges_are_scored() -> None:
    groups = tuple(f"G{i}" for i in range(10))
    bias, static = gate.pair_bias_from_group_losses(_losses(groups), groups)
    design = np.zeros((4, 5, 6, BID_FEATURE_DIM), dtype=np.float64)
    indices = gate.residual_pair_indices(
        design, ScalarBidderModel(np.zeros(BID_FEATURE_DIM)), bias
    )
    assert indices.shape == (4, 5)
    for target in range(5):
        expected = reporter_pairs(target).index(static[target])
        np.testing.assert_array_equal(indices[:, target], expected)

    flipped = bias.values.copy()
    flipped[2, 5] = 100.0
    assert np.all(gate.residual_pair_indices(
        design, ScalarBidderModel(np.zeros(BID_FEATURE_DIM)), PairBias(flipped)
    )[:, 2] == 5)


def test_label_and_target_current_are_not_actor_schedule_inputs() -> None:
    record = _record(1, "ADL1")
    weights = np.zeros(BID_FEATURE_DIM)
    weights[0] = 1.0
    bidder = ScalarBidderModel(weights)
    bias = PairBias(np.arange(30, dtype=np.float64).reshape(5, 6) / 100)
    before = gate.actor_residual_pair_indices(record, bidder, bias, feature_kind="local")
    changed_labels = replace(record, labels=np.roll(record.labels, 19))
    np.testing.assert_array_equal(
        before,
        gate.actor_residual_pair_indices(changed_labels, bidder, bias, feature_kind="local"),
    )
    values = record.values.copy()
    values[:, 3] += 9999.0
    after = gate.actor_residual_pair_indices(
        replace(record, values=values), bidder, bias, feature_kind="local"
    )
    np.testing.assert_array_equal(before[:, 3], after[:, 3])


def test_outer_held_mutation_cannot_change_bias_or_fit(monkeypatch) -> None:
    monkeypatch.setattr(base, "_fit_decoder", lambda *args: _zero_decoder())
    records = _records()

    def signature(data):
        rows = base._DecoderRows(data, ML_BOTH_ARMS_CLASS_CODES)
        outer = tuple(row for row in data if row.run_name != "ADL1")
        trained = gate._train_outer_residual(
            outer, "ADL1", rows, ML_BOTH_ARMS_CLASS_CODES, 1e-3
        )
        bidders, ablation, bias, static, weights, inner, provenance = trained
        return (
            {kind: base._model_sha(model) for kind, model in bidders.items()},
            base._model_sha(ablation), bias.values.tolist(), static, weights, inner,
            provenance,
        )

    baseline = signature(records)
    labels = tuple(
        replace(row, labels=np.roll(row.labels, 64)) if row.run_name == "ADL1" else row
        for row in records
    )
    values = tuple(
        replace(row, values=row.values + 123.0) if row.run_name == "ADL1" else row
        for row in records
    )
    assert signature(labels) == baseline
    assert signature(values) == baseline


def test_controls_share_bias_and_additive_v1_ablation_does_not(monkeypatch) -> None:
    weight_calls: list[tuple[str, ...]] = []
    original_weights = gate._bidder_weights

    def tracking_weights(fit, rows, classes):
        weight_calls.append(tuple(record.group_id for record in fit))
        return original_weights(fit, rows, classes)

    monkeypatch.setattr(base, "_fit_decoder", lambda *args: _zero_decoder())
    monkeypatch.setattr(gate, "_bidder_weights", tracking_weights)
    result = gate.run_opportunity_residual_gate(_records())
    schedules = result["schedule_pair_indices_by_arm"]
    assert result["schema"] == "autorole.opportunity-residual-selector-result.unbound.v2"
    assert result["evidence_scope"] == "in_memory_s1_s2_nested_oof_unbound_v2"
    assert "additive_v1_ablation" in result["metrics_by_arm"]
    assert set(result["pair_bias_by_fold"]) == set(RUN_NAMES)
    assert set(result["bias_provenance_by_fold"]) == set(RUN_NAMES)
    assert result["counts"]["pair_bias_constants_per_fold"] == 30
    assert result["counts"]["pair_edge_evaluations_per_target"] == 6
    expected_weight_calls = [
        tuple(
            record.group_id
            for record in _records()
            if record.run_name not in {held, teacher}
        )
        for held in RUN_NAMES
        for teacher in RUN_NAMES
        if teacher != held
    ]
    assert weight_calls == expected_weight_calls
    assert result["counts"]["correlated_subject_run_target_groups"] == 60
    assert len(result["run_metrics"]) == 12
    assert len(result["fold_metrics"]) == 6
    assert result["budget"]["actual_selection_compute_equal"] is False
    assert result["budget"]["compute_airtime_or_energy_equality_claim"] is False
    assert result["scientific_flags"]["controls_share_fold_pair_bias"] is True
    assert result["scientific_flags"]["additive_v1_ablation_uses_pair_bias"] is False
    shared = result["pair_bias_sha256_by_arm_by_fold"]
    for held in RUN_NAMES:
        assert len({shared[arm][held] for arm in ("learned", "identity_only", "clock_only")}) == 1
        assert shared["learned"][held] == result["hashes"]["models"]["pair_bias"][held]
    assert result["checks"]["all"] is False


def test_frozen_additive_v1_ablation_and_static_are_differentially_exact(monkeypatch) -> None:
    monkeypatch.setattr(base, "_fit_decoder", lambda *args: _zero_decoder())
    records = _records()
    rows = base._DecoderRows(records, ML_BOTH_ARMS_CLASS_CODES)
    outer = tuple(record for record in records if record.run_name != "ADL1")
    residual = gate._train_outer_residual(
        outer, "ADL1", rows, ML_BOTH_ARMS_CLASS_CODES, 1e-3
    )
    v1 = base._train_outer_bidders(
        outer, "ADL1", rows, ML_BOTH_ARMS_CLASS_CODES, 1e-3
    )
    _, additive_v1, _, residual_static, *_ = residual
    v1_bidders, v1_static, *_ = v1
    np.testing.assert_array_equal(additive_v1.weights, v1_bidders["local"].weights)
    assert base._model_sha(additive_v1) == base._model_sha(v1_bidders["local"])
    assert residual_static == v1_static


def test_v2_uses_original_frozen_threshold_conjunction() -> None:
    metrics = {
        "learned_relative_gain": .03,
        "oracle_headroom_recovery_fraction": .25,
        "adjacent_pair_change_fraction": .20,
        "gain_over_identity_only": .01,
        "gain_over_clock_only": .01,
        "gain_over_schedule_shift_p95": .01,
        "schedule_shift_retained_positive_gain": .50,
    }
    counts = {"fold_wins": 4, "run_wins": 8, "cell_wins": 36}
    assert gate.evaluate_gate_checks(metrics, counts)["all"] is True
    assert gate.FAILURE_SCOPE == "reject_static_anchored_additive_residual_v2_family"
    assert gate.PASS_SCOPE == "allow_only_source_bound_lifecycle_freeze_for_residual_v2_host_mechanism_review"
