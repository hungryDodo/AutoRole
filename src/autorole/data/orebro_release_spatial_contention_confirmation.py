"""No-refit held-condition confirmation for Örebro event-conditioned slot reuse."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from autorole.data.orebro_3dsen import Orebro3DSENData
from autorole.data.orebro_release_spatial_contention import (
    ColorSchedule,
    _cases,
    _color_arm,
    _control_arm,
    public_hash_colors,
)
from autorole.data.orebro_release_spatial_contention_confirmation_config import SCHEMA
from autorole.data.orebro_release_suppression_protocol import SuppressionSpec


def _pair_keys(arm: Mapping[str, Any]) -> set[tuple[int, int, int, str]]:
    return {
        (
            int(row["experiment_id"]),
            int(row["monitoring_start_block"]),
            int(row["network_seed"]),
            str(row["feature_trace_sha256"]),
        )
        for row in arm["case_rows"]
    }


def _assert_paired(*arms: Mapping[str, Any]) -> None:
    if not arms:
        raise ValueError("Örebro confirmation has no arms")
    keys = _pair_keys(arms[0])
    count = len(arms[0]["case_rows"])
    if len(keys) != count:
        raise ValueError("Örebro confirmation reference has duplicate rows")
    if any(_pair_keys(arm) != keys or len(arm["case_rows"]) != count for arm in arms[1:]):
        raise ValueError("Örebro confirmation arms are not exactly paired")


def _experiment_map(arm: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    rows = {int(row["experiment_id"]): row for row in arm["by_experiment"]}
    if len(rows) != len(arm["by_experiment"]):
        raise ValueError("Örebro confirmation has duplicate experiment summaries")
    return rows


def _gain(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> float:
    denominator = float(reference["mean_decision_loss_s"])
    if denominator <= 0.0:
        raise ValueError("Örebro confirmation reference loss must be positive")
    return (denominator - float(candidate["mean_decision_loss_s"])) / denominator


def componentwise_positive_proxy_dominance(
    candidate: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any]:
    """Prove a charge ordering without selecting numerical radio-current weights."""

    components = {
        "tx_frame_bytes": (
            int(candidate["tx_frame_bytes"]), int(reference["tx_frame_bytes"])
        ),
        "ack_tx_frame_bytes": (
            int(candidate["ack_tx_frame_bytes"]), int(reference["ack_tx_frame_bytes"])
        ),
        "ack_rx_frame_bytes": (
            int(candidate["ack_rx_frame_bytes"]), int(reference["ack_rx_frame_bytes"])
        ),
        "total_listen_slots": (
            int(candidate["sink_listen_slots"]) + int(candidate["sensor_listen_slots"]),
            int(reference["sink_listen_slots"]) + int(reference["sensor_listen_slots"]),
        ),
    }
    nonincrease = {name: cand <= ref for name, (cand, ref) in components.items()}
    any_strict = any(cand < ref for cand, ref in components.values())
    return {
        "components": {
            name: {"candidate": cand, "reference": ref}
            for name, (cand, ref) in components.items()
        },
        "componentwise_nonincrease": nonincrease,
        "all_nonincreasing": all(nonincrease.values()),
        "any_strict_decrease": any_strict,
        "dominates_for_shared_positive_coefficients": bool(
            all(nonincrease.values()) and any_strict
        ),
        "measured_energy_claim": False,
    }


def evaluate_confirmation_gate(
    candidate: Mapping[str, Any],
    unique_timer: Mapping[str, Any],
    static: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    _assert_paired(candidate, unique_timer, static)
    cand = candidate["aggregate"]
    unique = unique_timer["aggregate"]
    fixed = static["aggregate"]
    candidate_by = _experiment_map(candidate)
    unique_by = _experiment_map(unique_timer)
    static_by = _experiment_map(static)
    experiment_ids = sorted(candidate_by)
    if experiment_ids != list(config["confirmation"]["test_experiments"]):
        raise ValueError("Örebro confirmation experiment roster changed")
    task_not_worse_by_experiment = {
        experiment_id: (
            float(candidate_by[experiment_id]["mean_decision_loss_s"])
            <= float(unique_by[experiment_id]["mean_decision_loss_s"])
        )
        for experiment_id in experiment_ids
    }
    static_gains = {
        experiment_id: _gain(candidate_by[experiment_id], static_by[experiment_id])
        for experiment_id in experiment_ids
    }
    dominance = componentwise_positive_proxy_dominance(cand, unique)
    unique_checks = {
        "task_not_worse_overall": cand["mean_decision_loss_s"] <= unique["mean_decision_loss_s"],
        "task_not_worse_each_experiment": all(task_not_worse_by_experiment.values()),
        "false_alarm_not_above": cand["false_alarm_rate"] <= unique["false_alarm_rate"],
        "miss_not_above": cand["miss_rate"] <= unique["miss_rate"],
        "payload_not_above": cand["attempted_payload_bytes"] <= unique["attempted_payload_bytes"],
        "maximum_latency_below": (
            cand["maximum_alarm_transport_latency_us"]
            < unique["maximum_alarm_transport_latency_us"]
        ),
        "datasheet_charge_below": (
            cand["datasheet_radio_charge_nC"] < unique["datasheet_radio_charge_nC"]
        ),
        "componentwise_proxy_dominance": dominance[
            "dominates_for_shared_positive_coefficients"
        ],
    }
    static_gain = _gain(cand, fixed)
    static_checks = {
        "minimum_task_gain": static_gain >= float(config["gate"]["minimum_task_gain_vs_static"]),
        "minimum_positive_experiments": sum(value > 0.0 for value in static_gains.values())
        >= int(config["gate"]["minimum_positive_experiments_vs_static"]),
        "false_alarm_not_above": cand["false_alarm_rate"] <= fixed["false_alarm_rate"],
        "miss_not_above": cand["miss_rate"] <= fixed["miss_rate"],
        "payload_not_above": cand["attempted_payload_bytes"] <= fixed["attempted_payload_bytes"],
    }
    passed = all(unique_checks.values()) and all(static_checks.values())
    return {
        "candidate": candidate["identity"],
        "primary_reference": unique_timer["identity"],
        "coverage_reference": static["identity"],
        "task_not_worse_than_unique_by_experiment": task_not_worse_by_experiment,
        "task_gain_vs_static_by_experiment": static_gains,
        "task_gain_vs_static_overall": static_gain,
        "unique_timer_checks": unique_checks,
        "static_checks": static_checks,
        "resource_sensitivity": dominance,
        "all_checks_pass": passed,
        "decision": "CONFIRM" if passed else "STOP_AND_DIAGNOSE",
    }


def _validate_parent(
    config: Mapping[str, Any],
    parent_config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
) -> None:
    frozen = config["frozen_candidate"]
    if parent_result.get("decision") != "PROMOTE_NOMINAL_SPATIAL_COLORING_TO_FRESH_CONFIRMATION_DESIGN":
        raise ValueError("Örebro confirmation parent decision changed")
    if parent_result["consumed_validation"]["selected_nominal_grid"] != frozen["identity"]:
        raise ValueError("Örebro confirmation selected parent arm changed")
    selected = next(
        arm
        for arm in parent_result["train_parallel_screen"]["arms"]
        if arm["identity"] == frozen["identity"]
    )
    if selected["spec"] != {
        "kind": "nominal_grid_color",
        "color_count": frozen["color_count"],
        "slot_phase": frozen["slot_phase"],
        "node_colors": frozen["node_colors"],
        "mapping_sha256": frozen["mapping_sha256"],
    }:
        raise ValueError("Örebro confirmation frozen schedule changed")
    if parent_result.get("provenance", {}).get("test_experiments_used") != []:
        raise ValueError("Örebro confirmation parent unexpectedly used test experiments")
    if parent_result.get("provenance", {}).get("git_commit") != config["parent"][
        "execution_commit"
    ]:
        raise ValueError("Örebro confirmation parent execution commit changed")
    if parent_result.get("config") != parent_config:
        raise ValueError("Örebro confirmation parent config/result binding changed")


def run_orebro_spatial_confirmation(
    data: Orebro3DSENData,
    config: Mapping[str, Any],
    parent_config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
    detector_config: Mapping[str, Any],
) -> dict[str, Any]:
    if config.get("schema") != SCHEMA:
        raise ValueError("wrong Örebro spatial confirmation schema")
    _validate_parent(config, parent_config, parent_result)
    experiments = {item.condition.experiment_id: item for item in data.experiments}
    test_ids = tuple(int(value) for value in config["confirmation"]["test_experiments"])
    if data.opened_partitions != ("test",) or set(experiments) != set(test_ids):
        raise ValueError("Örebro confirmation requires exactly the held-condition test partition")
    cases = _cases(experiments, test_ids, detector_config)
    starts = {
        int(row["monitoring_start_block"])
        for row in cases
    }
    if starts != set(config["confirmation"]["monitoring_start_blocks"]):
        raise ValueError("Örebro confirmation monitoring-start roster changed")
    seeds = tuple(int(value) for value in config["confirmation"]["test_network_seeds"])
    frozen = config["frozen_candidate"]
    candidate_spec = ColorSchedule(
        "nominal_grid_color",
        int(frozen["color_count"]),
        tuple(int(value) for value in frozen["node_colors"]),
        slot_phase=int(frozen["slot_phase"]),
    )
    if candidate_spec.identity != frozen["identity"]:
        raise ValueError("Örebro confirmation candidate identity changed")
    public_hash_spec = ColorSchedule("public_hash_color", 4, public_hash_colors(4))
    candidate = _color_arm(cases, candidate_spec, parent_config, seeds)
    public_hash = _color_arm(cases, public_hash_spec, parent_config, seeds)
    controls = [
        _control_arm(
            cases,
            SuppressionSpec("unique_priority_timer", "unique_priority_timer", 162),
            parent_config,
            seeds,
        ),
        _control_arm(
            cases,
            SuppressionSpec("weighted_backoff", "weighted_backoff", 8, score_exponent=0.0),
            parent_config,
            seeds,
        ),
        _control_arm(
            cases,
            SuppressionSpec("fixed_train_static_unique_slots", "static", 4),
            parent_config,
            seeds,
        ),
    ]
    if {public_hash["identity"], *(arm["identity"] for arm in controls)} != set(
        config["controls"]
    ):
        raise ValueError("Örebro confirmation control roster changed")
    unique = next(arm for arm in controls if arm["identity"] == config["primary_reference"])
    static = next(arm for arm in controls if arm["identity"] == config["coverage_reference"])
    _assert_paired(candidate, public_hash, *controls)
    gate = evaluate_confirmation_gate(candidate, unique, static, config)
    conditions = [
        {
            "experiment_id": experiment_id,
            "source_cell": list(experiments[experiment_id].condition.source_cell),
            "source_strength": experiments[experiment_id].condition.source_strength,
            "artificial_airflow": experiments[experiment_id].condition.artificial_airflow,
            "window": experiments[experiment_id].condition.window,
        }
        for experiment_id in test_ids
    ]
    return {
        "schema": SCHEMA,
        "decision": (
            "CONFIRM_EVENT_CONDITIONED_SPATIAL_SLOT_REUSE"
            if gate["all_checks_pass"]
            else "STOP_AND_DIAGNOSE_HELD_CONDITION_FAILURE"
        ),
        "held_condition_test": {
            "experiment_conditions_evaluator_only": conditions,
            "candidate": candidate,
            "public_hash_control": public_hash,
            "protocol_controls": controls,
            "gate": gate,
        },
        "replication_interpretation": {
            "whole_source_experiments": len(test_ids),
            "detector_case_rows": len(cases),
            "network_seed_repetitions": len(seeds),
            "deterministic_rows_are_not_independent_task_units": True,
        },
        "claim_boundary": (
            "Held-condition test evidence for event-conditioned nominal sensing-grid slot reuse "
            "under an analytic single-hop mutual-overhearing model. Graph coloring is established "
            "prior work and this nominal grid is not a measured interference graph. Not globally "
            "fresh-source, measured energy/radio, active sensing, role, learner, simulator, "
            "firmware, hardware or deployment evidence."
        ),
    }


__all__ = [
    "componentwise_positive_proxy_dominance",
    "evaluate_confirmation_gate",
    "run_orebro_spatial_confirmation",
]
