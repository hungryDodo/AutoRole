from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

import autorole.train.opportunity_pair_interaction_contract as contract_module
import autorole.train.opportunity_pair_interaction_gate as gate
import autorole.train.opportunity_pair_interaction_reporting as reporting
import autorole.train.opportunity_selector_gate as base
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    WeightedRidgeModel,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import OpportunityTrainRun, RUN_NAMES
from autorole.train.opportunity_pair_interaction_fit import (
    BilinearFitDiagnostics,
    BilinearFitResult,
    FROZEN_BILINEAR_FIT_PROTOCOL,
    fit_protocol_sha256,
)
from autorole.train.opportunity_pair_interaction_model import (
    LocalEmbeddingModel,
    StaticAnchoredBilinearModel,
    interaction_from_unique_parameters,
)
from autorole.train.opportunity_pair_interaction_validation import validate_unbound
from autorole.train.opportunity_residual_model import PairBias
from autorole.train.opportunity_selector_model import BID_FEATURE_DIM


def _record(subject: int, run_name: str) -> OpportunityTrainRun:
    classes = ML_BOTH_ARMS_CLASS_CODES
    steps = 32 + 64 * len(classes)
    run_index = RUN_NAMES.index(run_name)
    values = np.empty((steps, 5, 13), dtype=np.float64)
    for node in range(5):
        values[:, node] = (
            subject + node + run_index / 10 + np.arange(steps)[:, None] / steps
        )
    labels = np.zeros(steps, dtype=np.int64)
    for index, code in enumerate(classes):
        labels[32 + 64 * index : 32 + 64 * (index + 1)] = code
    return OpportunityTrainRun(
        subject,
        run_name,
        values,
        np.ones_like(values),
        labels,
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


def _zero_fit(pair_bias: PairBias, row_count: int = 1) -> BilinearFitResult:
    protocol_sha = fit_protocol_sha256(FROZEN_BILINEAR_FIT_PROTOCOL)
    trace = (("spectral_initialization", 0.0),)
    updates = 8
    if row_count == 5_400:
        trace += tuple((f"adam_epoch_{epoch}", 0.0) for epoch in range(1, 9))
        updates = 16
    return BilinearFitResult(
        model=StaticAnchoredBilinearModel(
            pair_bias,
            LocalEmbeddingModel(np.zeros((BID_FEATURE_DIM, 2))),
            interaction_from_unique_parameters(np.zeros((5, 3))),
        ),
        diagnostics=BilinearFitDiagnostics(
            protocol_sha256=protocol_sha,
            row_count=row_count,
            zero_weighted_mse=0.0,
            spectral_weighted_mse=0.0,
            final_weighted_mse=0.0,
            best_weighted_mse=0.0,
            selected_stage="zero_interaction",
            optimizer_updates=updates,
            weighted_mse_by_stage=trace,
            feature_rms_sha256="0" * 64,
        ),
    )


def _state_sensitive_model() -> StaticAnchoredBilinearModel:
    weights = np.zeros((BID_FEATURE_DIM, 2), dtype=np.float64)
    weights[0, 0] = 1.0
    interaction = np.zeros((5, 3), dtype=np.float64)
    interaction[:, 0] = 1.0
    return StaticAnchoredBilinearModel(
        PairBias(np.zeros((5, 6), dtype=np.float64)),
        LocalEmbeddingModel(weights),
        interaction_from_unique_parameters(interaction),
    )


def test_actor_endpoint_rows_are_canonical_and_target_current_is_isolated() -> None:
    record = _record(1, "ADL1")
    endpoints = gate.actor_pair_endpoint_features(record, feature_kind="local")
    assert endpoints.shape == (18, 5, 6, 2, BID_FEATURE_DIM)
    for target in range(5):
        for pair_index, pair in enumerate(reporter_pairs(target)):
            left, right = endpoints[0, target, pair_index]
            assert left[-5 + pair[0]] == 1.0
            assert right[-5 + pair[1]] == 1.0

    model = _state_sensitive_model()
    before = gate.actor_bilinear_pair_indices(record, model, feature_kind="local")
    changed_labels = replace(record, labels=np.roll(record.labels, 17))
    np.testing.assert_array_equal(
        before,
        gate.actor_bilinear_pair_indices(
            changed_labels, model, feature_kind="local"
        ),
    )
    values = record.values.copy()
    values[:, 3] += 10_000.0
    after = gate.actor_bilinear_pair_indices(
        replace(record, values=values), model, feature_kind="local"
    )
    np.testing.assert_array_equal(before[:, 3], after[:, 3])

    reporter_values = record.values.copy()
    reporter_values[:, 0] += 10_000.0
    reporter_after = gate.actor_bilinear_pair_indices(
        replace(record, values=reporter_values), model, feature_kind="local"
    )
    assert np.any(before[:, 3] != reporter_after[:, 3])


def test_zero_interaction_scores_all_six_edges_and_reproduces_static() -> None:
    record = _record(1, "ADL1")
    endpoints = gate.actor_pair_endpoint_features(record, feature_kind="identity")
    bias_values = np.arange(30, dtype=np.float64).reshape(5, 6)
    model = _zero_fit(PairBias(bias_values)).model
    indices = gate.bilinear_pair_indices(endpoints, model)
    assert indices.shape == (18, 5)
    np.testing.assert_array_equal(indices, np.full((18, 5), 5, dtype=np.int8))

    interaction = np.zeros((5, 3), dtype=np.float64)
    interaction[2, 0] = 1_000.0
    active = StaticAnchoredBilinearModel(
        model.pair_bias,
        LocalEmbeddingModel(
            np.pad(np.eye(2), ((0, BID_FEATURE_DIM - 2), (0, 0)))
        ),
        interaction_from_unique_parameters(interaction),
    )
    changed = gate.bilinear_pair_indices(endpoints, active)
    assert np.all((0 <= changed) & (changed < 6))


def test_outer_held_mutation_cannot_change_fit_signatures(monkeypatch) -> None:
    monkeypatch.setattr(base, "_fit_decoder", lambda *args: _zero_decoder())
    records = _records()

    def signature(data):
        rows = base._DecoderRows(data, ML_BOTH_ARMS_CLASS_CODES)
        outer = tuple(row for row in data if row.run_name != "ADL1")
        trained = gate.train_outer_bilinear_models(
            outer, "ADL1", rows, ML_BOTH_ARMS_CLASS_CODES, 1e-3
        )
        models, bias, static, weights, inner, provenance = trained
        return (
            {kind: gate.bilinear_model_sha256(model.model) for kind, model in models.items()},
            bias.values.tolist(),
            static,
            weights,
            inner,
            provenance,
        )

    baseline = signature(records)
    changed_labels = tuple(
        replace(row, labels=np.roll(row.labels, 64))
        if row.run_name == "ADL1"
        else row
        for row in records
    )
    changed_values = tuple(
        replace(row, values=row.values + 123.0)
        if row.run_name == "ADL1"
        else row
        for row in records
    )
    assert signature(changed_labels) == baseline
    assert signature(changed_values) == baseline


def test_full_unbound_core_preserves_nested_weights_budget_and_gate(monkeypatch) -> None:
    weight_calls: list[tuple[str, ...]] = []
    fit_calls: list[tuple[int, PairBias]] = []
    original_weights = base._weights

    def tracking_weights(records, rows, classes):
        weight_calls.append(tuple(record.group_id for record in records))
        return original_weights(records, rows, classes)

    def zero_fit(rows, pair_bias, **kwargs):
        fit_calls.append((len(rows.left_features), pair_bias))
        return _zero_fit(pair_bias, len(rows.left_features))

    monkeypatch.setattr(base, "_fit_decoder", lambda *args: _zero_decoder())
    monkeypatch.setattr(base, "_weights", tracking_weights)
    monkeypatch.setattr(gate, "fit_static_anchored_bilinear", zero_fit)
    result = gate.run_opportunity_pair_interaction_gate(_records())

    assert result["schema"] == (
        "autorole.opportunity-pair-interaction-result.unbound.v3"
    )
    assert result["evidence_scope"] == (
        "in_memory_s1_s2_nested_oof_pair_interaction_unbound_v3"
    )
    assert len(fit_calls) == 18
    assert all(count == 5_400 for count, _ in fit_calls)
    assert sum(len(call) == 10 for call in weight_calls) == 6
    assert sum(len(call) == 8 for call in weight_calls) == 30
    assert result["counts"]["outer_folds"] == 6
    assert result["counts"]["subject_runs"] == 12
    assert result["counts"]["correlated_subject_run_target_groups"] == 60
    assert set(result["metrics_by_arm"]) == set(base.ARMS)
    assert result["budget"]["task_dependent_bid_scalars_per_window"] == 8
    assert result["budget"]["reporter_embedding_shared_weight_parameters"] == 124
    assert result["budget"]["reporter_embedding_linear_map_shape"] == [62, 2]
    assert result["budget"][
        "reporter_embedding_scalar_dot_products_per_candidate_per_target"
    ] == 2
    assert result["budget"][
        "reporter_embedding_multiply_accumulate_terms_per_candidate_per_target"
    ] == 124
    assert result["budget"][
        "reporter_embedding_multiply_accumulate_terms_per_target_window"
    ] == 496
    assert result["budget"]["target_pair_edges_evaluated_per_window"] == 6
    assert result["budget"]["communication_equal_to_v1_v2"] is False
    assert result["budget"]["compute_airtime_or_energy_equality_claim"] is False
    flags = result["scientific_flags"]
    assert flags["input_declared_s1_s2_subjects_only"] is True
    assert flags["source_archive_access_attested_by_unbound_core"] is False
    assert flags["lifecycle_must_attest_s3_s4_and_test_access"] is True
    assert "s3_or_s4_opened" not in flags
    assert "validation_subject_s3_reused" not in flags
    assert "held_out_test_consulted" not in flags
    assert flags["negative_result_scope"] == (
        "frozen_two_dimensional_bilinear_representation_and_fit_protocol_only"
    )
    assert flags["failure_proves_all_pair_interaction_selectors_unrealizable"] is False
    assert result["checks"]["all"] is False
    assert result["unbound_scope_action"] == gate.FAILURE_SCOPE
    validate_unbound(
        result,
        {
            "on_pass": gate.PASS_SCOPE,
            "on_failure": gate.FAILURE_SCOPE,
        },
    )


def test_v3_uses_the_authoritative_g2_primary_conjunction_only() -> None:
    metrics = {
        "learned_relative_gain": 0.03,
        "oracle_headroom_recovery_fraction": 0.20,
        "schedule_shift_retained_positive_gain": 0.30,
        # These remain diagnostics and deliberately fail their historical limits.
        "adjacent_pair_change_fraction": 0.0,
        "gain_over_identity_only": -1.0,
        "gain_over_clock_only": -1.0,
        "gain_over_schedule_shift_p95": -1.0,
    }
    counts = {"fold_wins": 5, "run_wins": 9, "cell_wins": 0}
    assert gate.evaluate_gate_checks(metrics, counts) == {
        "learned_relative_gain": True,
        "oracle_headroom_recovery_fraction": True,
        "schedule_shift_retained_positive_gain": True,
        "fold_wins": True,
        "run_wins": True,
        "all": True,
    }
    contract = yaml.safe_load(
        Path("configs/experiments/opportunity_pair_interaction_gate_v3.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert gate.FAILURE_SCOPE == contract["gate"]["failure_scope"]
    assert gate.FAILURE_SCOPE == contract["on_failure"]
    assert contract["gate"]["historical_v1_v2_ablation_metrics_recomputed"] is False
    assert contract["gate"]["reference_arm"] == "train_static"
    assert contract["gate"]["non_gating_diagnostics"] == [
        "adjacent_pair_change_fraction",
        "gain_over_identity_only",
        "gain_over_clock_only",
        "cell_wins",
        "gain_over_schedule_shift_p95",
    ]


@pytest.mark.parametrize(
    ("metric", "metric_value", "count", "count_value", "failed_check"),
    [
        ("learned_relative_gain", math.nextafter(0.03, -math.inf), None, None,
         "learned_relative_gain"),
        ("oracle_headroom_recovery_fraction", math.nextafter(0.20, -math.inf),
         None, None, "oracle_headroom_recovery_fraction"),
        ("schedule_shift_retained_positive_gain", math.nextafter(0.30, math.inf),
         None, None, "schedule_shift_retained_positive_gain"),
        (None, None, "fold_wins", 4, "fold_wins"),
        (None, None, "run_wins", 8, "run_wins"),
    ],
)
def test_g2_primary_boundaries_fail_immediately_beyond_the_limit(
    metric, metric_value, count, count_value, failed_check
) -> None:
    metrics = {
        "learned_relative_gain": 0.03,
        "oracle_headroom_recovery_fraction": 0.20,
        "schedule_shift_retained_positive_gain": 0.30,
    }
    counts = {"fold_wins": 5, "run_wins": 9}
    if metric is not None:
        metrics[metric] = metric_value
    if count is not None:
        counts[count] = count_value
    checks = gate.evaluate_gate_checks(metrics, counts)
    assert checks[failed_check] is False
    assert checks["all"] is False


def test_pair_interaction_aggregation_always_uses_train_static_reference(
    monkeypatch,
) -> None:
    groups = [f"S{subject}-{fold}" for subject in (1, 2) for fold in RUN_NAMES]
    losses = {
        "local": 0.05,
        "train_static": 0.10,
        "round_robin": 0.11,
        "learned": 0.09,
        "identity_only": 0.12,
        "clock_only": 0.13,
        "target_aware_oracle": 0.05,
    }
    cells = [
        {"group": group, "fold": group.split("-", 1)[1], "target": target,
         "losses": {arm: float(value) for arm, value in losses.items()}}
        for group in groups
        for target in range(5)
    ]
    learned = {group: np.zeros((2, 5), dtype=np.int8) for group in groups}
    context = {group: (None, None, None) for group in groups}
    monkeypatch.setattr(
        reporting.base,
        "run_local_schedule_shift",
        lambda schedules, seed: (schedules, {group: 1 for group in groups}),
    )
    monkeypatch.setattr(
        reporting.base,
        "_cell_losses",
        lambda *args, **kwargs: {
            target: {"shifted": 0.09} for target in range(5)
        },
    )
    result = reporting.aggregate_pair_interaction(
        cells, {"learned": learned}, context, 73, 1
    )
    _, metrics, counts, reference, *_ = result
    assert reference == "train_static"
    assert metrics["learned_relative_gain"] == pytest.approx(0.10)
    assert counts["run_wins"] == 12
    assert counts["fold_wins"] == 6


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value["gate"]["primary_threshold_conjunction"].__setitem__(
            "learned_relative_gain_min", 0.029), "G2 decision"),
        (lambda value: value["gate"].__setitem__("reference_arm", "local"),
         "G2 decision"),
        (lambda value: value["historical_context"]["additive_v1"].__setitem__(
            "arm_recomputed_by_v3_core", True), "historical context"),
        (lambda value: value.__setitem__("on_pass", "review_again"),
         "decision actions"),
        (lambda value: value["binding"].__setitem__("execute_authorized", True),
         "execution must remain unauthorized"),
    ],
)
def test_g2_science_contract_attacks_fail_closed(mutate, message) -> None:
    frozen = yaml.safe_load(
        Path("configs/experiments/opportunity_pair_interaction_gate_v3.yaml").read_text(
            encoding="utf-8"
        )
    )
    attacked = deepcopy(frozen)
    mutate(attacked)
    with pytest.raises(ValueError, match=message):
        contract_module._validate_contract(attacked)
