"""Evidence, baseline, metric, and kill semantics for the multistage design."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


EXPECTED_SELECTOR_BASELINES = [
    "uncertainty_threshold",
    "prior_ack_ewma",
    "additive_v1_historical_no_rerun",
    "residual_v2_historical_no_rerun",
    "bilinear_v3_g2_parent",
    "identity_only",
    "clock_only",
    "state_shuffle",
]


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _exact_keys(value: Any, expected: set[str], name: str) -> Mapping[str, Any]:
    mapping = _mapping(value, name)
    actual = set(mapping)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{name} has unexpected keys; missing={missing}, extra={extra}")
    return mapping


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_statistics_and_evidence(contract: Mapping[str, Any]) -> None:
    statistics = _mapping(contract["statistics"], "statistics")
    _require(statistics.get("formal_seed_count") == 5, "statistics requires five formal seeds")
    _require(
        statistics.get("minimum_direction_consistent_seeds") == 4,
        "G3 needs direction agreement in four of five seeds",
    )
    _require(statistics.get("g3_ci_must_exclude_zero") is True, "paired G3 CI must exclude zero")
    _require(statistics.get("sealed_test_consulted") is False, "sealed test must remain unconsulted")
    evidence = _mapping(contract["resource_evidence"], "resource_evidence")
    expected_evidence = {
        "quality",
        "flash",
        "whole_static_sram",
        "activation",
        "scratch",
        "stack",
        "runtime",
        "provisional_energy",
        "measured_energy",
        "combined_peak_sram",
    }
    _require(set(evidence) == expected_evidence, "resource evidence axes changed")
    separate_axes = (
        "quality",
        "flash",
        "whole_static_sram",
        "activation",
        "scratch",
        "stack",
        "runtime",
        "provisional_energy",
        "measured_energy",
    )
    for name in separate_axes:
        _require(
            evidence[name].get("aggregation") == "separate",
            f"{name} evidence must remain separate",
        )
    _require(evidence["flash"].get("release_limit_bytes") == 1_015_808, "Flash release limit changed")
    _require(evidence["stack"].get("unavailable_value") is None, "stack cannot be invented at design time")
    _require(
        evidence["runtime"].get("compute_and_end_to_end_separate") is True,
        "compute and end-to-end runtime must remain separate",
    )
    provisional = _mapping(evidence["provisional_energy"], "provisional_energy")
    _require(
        provisional.get("pareto_eligible") is False
        and provisional.get("paper_eligible") is False,
        "provisional energy is diagnostic only",
    )
    measured = _mapping(evidence["measured_energy"], "measured_energy")
    _require(
        measured.get("available_at_design") is False and measured.get("value") is None,
        "measured energy must be unavailable at design",
    )
    _require(
        measured.get("pareto_eligible_only_after_g6") is True,
        "measured energy cannot enter before G6",
    )
    _require(
        evidence["combined_peak_sram"].get("value") is None,
        "combined peak SRAM cannot be inferred by summation",
    )


def validate_baselines_metrics_and_kills(contract: Mapping[str, Any]) -> None:
    baselines = _exact_keys(
        contract["baselines"],
        {"information", "selector", "system", "parameter_matching"},
        "baselines",
    )
    _require(
        list(baselines["selector"]) == EXPECTED_SELECTOR_BASELINES,
        "historical negative selector baselines must remain marked no-rerun",
    )
    _require(
        list(baselines["information"])
        == [
            "local_only",
            "train_frozen_best_single",
            "train_frozen_static_pair_k2",
            "round_robin_pair_k2",
            "all_reporters",
            "target_aware_oracle_nondeployable",
        ],
        "information baselines changed",
    )
    _require(
        list(baselines["system"])
        == ["all_on", "fixed_duty", "fixed_k2", "static_safe_pair", "no_progressive_execution"],
        "system baselines changed",
    )
    metrics = _mapping(contract["metrics"], "metrics")
    _require(
        dict(_mapping(metrics.get("primary_g3_alternatives"), "G3 thresholds"))
        == {
            "task_relative_improvement_min": 0.03,
            "same_quality_cost_reduction_min": 0.15,
            "recovery_auc_relative_improvement_min": 0.10,
        },
        "G3 thresholds changed",
    )
    kills = _exact_keys(
        contract["kill_criteria"],
        {
            "before_nas",
            "during_nas",
            "during_pretraining",
            "before_opportunity_transfer",
            "before_marl",
            "during_g3",
            "failure_action",
        },
        "kill criteria",
    )
    _require(
        list(kills["before_nas"])
        == [
            "pre_g2_child_approval_missing",
            "opportunity_present_in_pre_g2_dataset_roster",
            "anchor_source_split_or_graph_hash_unbound",
        ],
        "kill criteria before NAS changed",
    )
    _require(
        list(kills["before_opportunity_transfer"])
        == [
            "g2_not_passed",
            "post_g2_child_approval_missing",
            "opportunity_source_split_or_graph_hash_unbound",
        ],
        "kill criteria before OPPORTUNITY transfer changed",
    )
    _require(
        list(kills["during_g3"])
        == [
            "fewer_than_four_of_five_seeds_directionally_agree",
            "paired_bootstrap_ci_crosses_zero",
            "no_registered_g3_primary_alternative_passes",
            "constraint_violation_exceeds_threshold",
            "parameter_matched_no_role_control_explains_gain",
            "role_shuffle_or_intervention_fails_mechanism_test",
        ],
        "kill criteria during G3 changed",
    )
    _require(
        kills["failure_action"]
        == "retain_best_supervised_selector_and_stop_marl_budget_expansion",
        "kill criteria failure action changed",
    )


__all__ = ["validate_baselines_metrics_and_kills", "validate_statistics_and_evidence"]
