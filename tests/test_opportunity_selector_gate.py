from __future__ import annotations

from dataclasses import replace
import inspect

import numpy as np

import autorole.train.opportunity_selector_gate as gate
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    WeightedRidgeModel,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import OpportunityTrainRun, RUN_NAMES
from autorole.train.opportunity_selector_model import (
    BID_FEATURE_DIM,
    ScalarBidderModel,
    fit_scalar_bidder,
)


def _record(subject: int, run_name: str) -> OpportunityTrainRun:
    classes = ML_BOTH_ARMS_CLASS_CODES
    steps = 32 + 64 * len(classes)
    run_index = RUN_NAMES.index(run_name)
    values = np.empty((steps, 5, 13), dtype=np.float64)
    for node in range(5):
        values[:, node] = subject + run_index / 10 + node + np.arange(steps)[:, None] / steps
    labels = np.zeros(steps, dtype=np.int64)
    for index, code in enumerate(classes):
        labels[32 + index * 64 : 32 + (index + 1) * 64] = code
    return OpportunityTrainRun(
        subject=subject,
        run_name=run_name,
        values=values,
        mask=np.ones_like(values),
        labels=labels,
        source_sha256=f"{subject * 10 + run_index:064x}",
    )


def _records() -> tuple[OpportunityTrainRun, ...]:
    return tuple(_record(subject, run) for subject in (1, 2) for run in RUN_NAMES)


def _zero_decoder() -> WeightedRidgeModel:
    return WeightedRidgeModel(
        np.zeros((323, len(ML_BOTH_ARMS_CLASS_CODES))),
        322,
        ML_BOTH_ARMS_CLASS_CODES,
    )


def test_nested_membership_holds_both_subjects_and_excludes_two_run_names() -> None:
    folds = gate.nested_fold_membership(_records())
    assert len(folds) == 6
    for held_name, fold in folds.items():
        assert fold["held_groups"] == [f"S1-{held_name}", f"S2-{held_name}"]
        assert len(fold["outer_fit_groups"]) == 10
        assert set(fold["inner_fit_groups"]) == set(RUN_NAMES) - {held_name}
        for teacher_name, groups in fold["inner_fit_groups"].items():
            assert len(groups) == 8
            assert all(
                not group.endswith(f"-{held_name}")
                and not group.endswith(f"-{teacher_name}")
                for group in groups
            )


def test_actor_schedule_cannot_read_label_target_current_or_counterfactual() -> None:
    record = _record(1, "ADL1")
    weights = np.zeros(BID_FEATURE_DIM)
    weights[0] = 1.0
    bidder = ScalarBidderModel(weights)
    before = gate.actor_pair_indices(record, bidder, feature_kind="local")

    changed_labels = replace(record, labels=np.roll(record.labels, 17))
    np.testing.assert_array_equal(
        before, gate.actor_pair_indices(changed_labels, bidder, feature_kind="local")
    )
    changed_values = record.values.copy()
    changed_values[:, 3] += 10000.0
    changed_target = replace(record, values=changed_values)
    after = gate.actor_pair_indices(changed_target, bidder, feature_kind="local")
    np.testing.assert_array_equal(before[:, 3], after[:, 3])

    forbidden = {"labels", "pair_predictions", "pair_losses", "target_values"}
    assert forbidden.isdisjoint(inspect.signature(gate.actor_pair_indices).parameters)


def test_exact_k2_round_robin_reset_and_run_local_schedule_shift() -> None:
    records = _records()[:2]
    rr = {record.group_id: gate.round_robin_pair_indices(record) for record in records}
    for schedule in rr.values():
        assert schedule.shape == (18, 5)
        np.testing.assert_array_equal(schedule[0], 0)
        np.testing.assert_array_equal(schedule[6], 0)
    pairs = gate.pair_node_schedules(rr)
    for values in pairs.values():
        assert values.shape == (18, 5, 2)
        for target in range(5):
            assert all(target not in pair for pair in values[:, target])

    shifted, offsets = gate.run_local_schedule_shift(rr, seed=73)
    for group, schedule in rr.items():
        assert 1 <= offsets[group] < len(schedule)
        np.testing.assert_array_equal(shifted[group], np.roll(schedule, offsets[group], axis=0))
        assert set(shifted[group].ravel()) == set(schedule.ravel())
    for invalid in (
        np.full((2, 5), 1.5),
        np.full((2, 5), np.nan),
    ):
        with np.testing.assert_raises_regex(ValueError, "pair-index schedule"):
            gate.pair_node_schedules({"invalid": invalid})


def test_outer_held_label_or_value_mutation_cannot_change_fit_models(monkeypatch) -> None:
    classes = ML_BOTH_ARMS_CLASS_CODES

    def data_bound_fit(records, rows, class_codes, ridge):
        weights = np.zeros((323, len(class_codes)), dtype=np.float64)
        checksum = sum(
            float(rows[record.group_id].window_labels.sum())
            + float(rows[record.group_id].design[0, 0])
            for record in records
        )
        weights[0, 0] = checksum
        return WeightedRidgeModel(weights, 322, class_codes)

    monkeypatch.setattr(gate, "_fit_decoder", data_bound_fit)
    records = _records()
    outer = tuple(row for row in records if row.run_name != "ADL1")

    def signatures(data):
        rows = gate._DecoderRows(data, classes)
        bidders, static, weights, inner = gate._train_outer_bidders(
            tuple(row for row in data if row.run_name != "ADL1"),
            "ADL1", rows, classes, 1e-3,
        )
        return (
            {name: gate._model_sha(model) for name, model in bidders.items()},
            static, weights, inner,
            gate._model_sha(gate._fit_decoder(outer, rows, classes, 1e-3)),
        )

    baseline = signatures(records)
    changed_labels = tuple(
        replace(row, labels=np.roll(row.labels, 64)) if row.run_name == "ADL1" else row
        for row in records
    )
    changed_values = tuple(
        replace(row, values=row.values + 123.0) if row.run_name == "ADL1" else row
        for row in records
    )
    assert signatures(changed_labels) == baseline
    assert signatures(changed_values) == baseline


def test_gate_arithmetic_is_all_conjunction_and_scoped_to_additive_v1() -> None:
    metrics = {
        "learned_relative_gain": 0.031,
        "oracle_headroom_recovery_fraction": 0.251,
        "adjacent_pair_change_fraction": 0.201,
        "gain_over_identity_only": 0.011,
        "gain_over_clock_only": 0.011,
        "gain_over_schedule_shift_p95": 0.011,
        "schedule_shift_retained_positive_gain": 0.49,
    }
    counts = {"fold_wins": 4, "run_wins": 8, "cell_wins": 36}
    checks = gate.evaluate_gate_checks(metrics, counts)
    assert checks["all"] is True
    for key in metrics:
        failed = dict(metrics)
        failed[key] = 0.0 if key != "schedule_shift_retained_positive_gain" else 0.51
        assert gate.evaluate_gate_checks(failed, counts)["all"] is False
    failed_counts = dict(counts, cell_wins=35)
    assert gate.evaluate_gate_checks(metrics, failed_counts)["all"] is False
    assert gate.FAILURE_SCOPE == "reject_v1_shared_additive_scalar_bidder_only"


def test_streaming_bidder_statistics_equal_public_weighted_ridge() -> None:
    rng = np.random.default_rng(9)
    design = rng.normal(size=(80, BID_FEATURE_DIM))
    targets = rng.normal(size=80)
    sample = rng.uniform(0.2, 2.0, size=80)
    expected = fit_scalar_bidder(design, targets, sample_weights=sample)
    gram = design.T @ (sample[:, None] * design)
    cross = design.T @ (sample * targets)
    actual = gate._fit_scalar_from_statistics(gram, cross, 1e-3)
    np.testing.assert_allclose(actual.weights, expected.weights, rtol=1e-10, atol=1e-10)


def test_full_core_reports_unbound_counts_membership_and_occupancy(monkeypatch) -> None:
    calls: list[tuple[str, ...]] = []
    weight_calls: list[tuple[str, ...]] = []
    original_weights = gate._weights

    def fake_fit(records, rows, class_codes, ridge):
        calls.append(tuple(record.group_id for record in records))
        return _zero_decoder()

    def tracking_weights(records, rows, class_codes):
        weight_calls.append(tuple(record.group_id for record in records))
        return original_weights(records, rows, class_codes)

    monkeypatch.setattr(gate, "_fit_decoder", fake_fit)
    monkeypatch.setattr(gate, "_weights", tracking_weights)
    result = gate.run_opportunity_selector_gate(_records())
    assert result["schema"] == "autorole.opportunity-selector-result.unbound.v1"
    assert result["evidence_scope"] == "in_memory_s1_s2_nested_oof_unbound"
    assert result["counts"]["correlated_subject_run_target_groups"] == 60
    assert result["counts"]["subject_runs"] == 12
    assert result["counts"]["outer_folds"] == 6
    assert sum(len(call) == 10 for call in calls) == 6
    assert sum(len(call) == 8 for call in calls) == 30
    assert sum(len(call) == 10 for call in weight_calls) == 6
    assert sum(len(call) == 8 for call in weight_calls) == 30
    assert set(result["metrics_by_arm"]) == {
        "local", "train_static", "round_robin", "learned", "identity_only",
        "clock_only", "target_aware_oracle",
    }
    assert set(result["schedule_pair_indices_by_arm"]) == set(result["metrics_by_arm"]) - {"local"}
    assert len(result["fold_metrics"]) == 6
    assert len(result["run_metrics"]) == 12
    assert len(result["cell_metrics"]) == 60
    assert result["metrics"]["gain_over_identity_only"] == (
        result["metrics"]["learned_relative_gain"]
        - result["metrics"]["identity_only_relative_gain"]
    )
    for target in range(5):
        occupancy = result["learned_pair_occupancy_by_target"][str(target)]
        assert sum(occupancy["counts"].values()) == 12 * 18
        assert 0 <= occupancy["max_fraction_spread"] <= 1
    assert result["scientific_flags"]["additive_scalar_can_represent_pair_synergy"] is False
    assert result["scientific_flags"]["failure_scope"] == gate.FAILURE_SCOPE
    assert result["scientific_flags"]["s3_or_s4_opened"] is False
