"""Frozen Beijing local-persistence x event-censoring attribution."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import (
    AccessCondition,
    freeze_periodic_actions,
    run_active_access_arm,
)
from autorole.data.beijing_pm25_active_access_factorial import (
    _comparison,
    _groups,
    _loss,
    _mean,
)
from autorole.data.beijing_pm25_hybrid_attribution import (
    freeze_periodic_event_actions,
    freeze_report_all_view,
)
from autorole.data.beijing_pm25_hybrid_sampling import (
    fit_residual_sensing_graph,
    freeze_hybrid_actions,
)
from autorole.data.beijing_pm25_state_space import fit_model, normalized


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_hybrid_attribution.yaml")
EXPECTED_SEEDS = tuple(range(2026090501, 2026090509))
ARM_SPECS = (
    ("periodic3_report_all__received_only", "periodic", "received_only"),
    ("periodic3_event_no_burst__received_only", "no_burst", "received_only"),
    ("periodic3_event_no_burst__naive_silence", "no_burst", "naive_silence"),
    ("periodic3_event_no_burst__loss_label_oracle", "no_burst", "loss_label_oracle"),
    ("local_burst1_event__received_only", "burst", "received_only"),
    ("local_burst1_event__naive_silence", "burst", "naive_silence"),
    ("local_burst1_event__loss_label_oracle", "burst", "loss_label_oracle"),
    ("local_burst1_report_all__received_only", "burst_all", "received_only"),
)
EXPECTED_ARMS = tuple(row[0] for row in ARM_SPECS)
PAIR_FIELDS = (
    "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
    "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
    "status_tx_attempts", "retry_attempts", "collision_attempts", "failed_frames",
    "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
    "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
)


def load_hybrid_attribution_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, task, model = (
        value.get("parent", {}), value.get("source", {}),
        value.get("task", {}), value.get("model", {}),
    )
    actions, transport, decision, limits = (
        value.get("actions", {}), value.get("transport", {}),
        value.get("decision", {}), value.get("limits", {}),
    )
    if (
        value.get("schema") != "autorole.beijing_pm25_hybrid_attribution"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_hybrid_attribution_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_hybrid_attribution_v1.json"
        or parent.get("result")
        != "outputs/p1r_beijing/beijing_pm25_hybrid_sampling_v1.json"
        or parent.get("sha256")
        != "8df73c55d3973c489f351c2c975aafdf9a223faf790ed7c2c1542c3fec2c8a04"
        or parent.get("decision") != "BEIJING_LOCAL_HYBRID_SENSING_PARETO_REPLICATED"
        or parent.get("selected_candidate") != "local_burst1__dedicated__naive_silence"
        or source.get("dataset_id") != "beijing_air_quality"
        or source.get("archive_relative_to_data_root")
        != "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
        or source.get("fresh_evaluation_reopened") is not False
        or task.get("target")
        != "one_hour_ahead_normalized_pm25_at_every_observed_target_station"
        or task.get("model") != "train_fitted_full_VAR1_Kalman"
        or float(task.get("event_trigger_rate", -1)) != 0.25
        or float(task.get("pm25_quantum_ug_m3", -1)) != 0.1
        or task.get("local_burst_cut")
        != "current_local_event_changes_own_activity_from_next_ordinal_only"
        or task.get("inactive_current_values_visible_to_policy") is not False
        or float(model.get("ridge", -1)) != 0.01
        or float(model.get("measurement_variance_fraction_of_process_diagonal", -1)) != 0.05
        or float(model.get("minimum_variance", -1)) != 1.0e-6
        or actions.get("threshold_source") != "parent_local_burst1_fit_calibration"
        or tuple(actions.get("sensing_states", ())) != ("periodic3_no_burst", "local_burst1")
        or tuple(actions.get("reporting_modes", ())) != ("report_all", "event")
        or tuple(actions.get("event_decoders", ()))
        != ("received_only", "naive_silence", "loss_label_oracle")
        or actions.get("report_all_decoder") != "received_only"
        or int(actions.get("expected_arms", -1)) != 8
        or int(actions.get("expected_rows_per_range", -1)) != 64
        or tuple(value.get("arms", ())) != EXPECTED_ARMS
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or transport.get("outcome_namespace") != "beijing_pm25_hybrid_attribution_v1"
        or transport.get("evidence_class") != "aggregate_iid_direct_star_not_native_radio"
        or float(transport.get("attempt_success_probability", -1)) != 0.9
        or int(transport.get("maximum_retries", -1)) != 1
        or tuple(int(transport.get(key, -1)) for key in (
            "frame_overhead_bytes", "measurement_payload_bytes",
            "status_payload_bytes", "ack_frame_bytes",
        )) != (9, 2, 1, 4)
        or float(decision.get("minimum_persistence_mse_gain", -1)) != 0.15
        or int(decision.get("minimum_positive_transport_seeds", -1)) != 6
        or float(decision.get("minimum_positive_days_fraction", -1))
        != 0.6666666666666666
        or decision.get("require_seed_and_daily_bootstrap_lower_above_zero") is not True
        or decision.get("require_received_only_and_naive_silence_both_pass") is not True
        or decision.get("loss_label_oracle_admission_eligible") is not False
        or limits.get("mechanism_select_and_already_consumed_audit_only") is not True
        or limits.get("no_fresh_year_reopen") is not True
        or limits.get("no_new_threshold_or_dwell_selection") is not True
        or limits.get("no_native_radio_airtime_energy_role_learner_firmware_hardware_deployment_or_ui_claim")
        is not True
    ):
        raise ValueError("Beijing hybrid-attribution boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing hybrid-attribution source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "mechanism_select", "consumed_audit")
    }  # type: ignore[return-value]


def _actions(trace, trigger, graph, start, stop, scale):
    periodic = freeze_periodic_actions(trace, start, stop)
    no_burst = freeze_periodic_event_actions(
        trace, trigger, start, stop, threshold_scale=scale,
    )
    burst = freeze_hybrid_actions(
        trace, trigger, graph, start, stop,
        policy="local_burst1", threshold_scale=scale,
    )
    return {
        "periodic": periodic,
        "no_burst": no_burst,
        "burst": burst,
        "burst_all": freeze_report_all_view(trace, burst),
    }


def _run_rows(trace, model, trigger, actions, config):
    rows, daily = [], {}
    condition = AccessCondition("dedicated", _loss(config))
    transport = config["transport"]
    for seed_value in transport["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        pairs: dict[str, list[dict[str, object]]] = {"no_burst": [], "burst": []}
        for arm, action_key, decoder in ARM_SPECS:
            row, days = run_active_access_arm(
                trace, model, trigger, actions[action_key], condition, decoder,
                transport_seed=seed,
                outcome_namespace=str(transport["outcome_namespace"]),  # type: ignore[index]
            )
            row.update({
                "arm": arm, "transport_seed": seed, "sensing_state": action_key,
                "reporting_mode": "event" if action_key in pairs else "report_all",
                "diagnostic_only": decoder == "loss_label_oracle",
            })
            rows.append(row)
            daily[(seed, arm)] = days
            if action_key in pairs:
                pairs[action_key].append(row)
        for action_key, paired in pairs.items():
            if len(paired) != 3:
                raise AssertionError(f"missing decoder factor for {action_key}")
            for field in PAIR_FIELDS:
                if len({str(row[field]) for row in paired}) != 1:
                    raise AssertionError(f"decoder changed paired field: {action_key}/{field}")
    if len(rows) != int(config["actions"]["expected_rows_per_range"]):  # type: ignore[index]
        raise AssertionError("Beijing hybrid-attribution row count changed")
    return rows, daily


def _effect(
    groups, day_groups, candidate: str, reference: str, seed: int,
) -> dict[str, object]:
    return _comparison(
        groups[candidate], groups[reference],
        day_groups[candidate], day_groups[reference], seed,
    )


def _passes(comparison: Mapping[str, object], config: Mapping[str, object]) -> bool:
    decision = config["decision"]
    return bool(
        float(comparison["mean_full_field_mse_gain"])
        >= float(decision["minimum_persistence_mse_gain"])  # type: ignore[index]
        and int(comparison["positive_transport_seeds"])
        >= int(decision["minimum_positive_transport_seeds"])  # type: ignore[index]
        and float(comparison["paired_seed_bootstrap_95"][0]) > 0  # type: ignore[index]
        and float(comparison["paired_daily_bootstrap_95"][0]) > 0  # type: ignore[index]
        and int(comparison["positive_days"]) >= math.ceil(
            int(comparison["day_count"])
            * float(decision["minimum_positive_days_fraction"])  # type: ignore[index]
        )
    )


def _summarize(rows, daily, config, seed_offset):
    groups, day_groups = _groups(rows, daily)
    aggregates = {arm: _mean(values) for arm, values in groups.items()}
    comparisons = {
        "persistence_received_only": _effect(
            groups, day_groups, "local_burst1_event__received_only",
            "periodic3_event_no_burst__received_only", seed_offset,
        ),
        "persistence_naive_silence": _effect(
            groups, day_groups, "local_burst1_event__naive_silence",
            "periodic3_event_no_burst__naive_silence", seed_offset + 1,
        ),
        "silence_value_with_burst": _effect(
            groups, day_groups, "local_burst1_event__naive_silence",
            "local_burst1_event__received_only", seed_offset + 2,
        ),
        "silence_value_without_burst": _effect(
            groups, day_groups, "periodic3_event_no_burst__naive_silence",
            "periodic3_event_no_burst__received_only", seed_offset + 3,
        ),
        "loss_label_oracle_vs_naive_burst": _effect(
            groups, day_groups, "local_burst1_event__loss_label_oracle",
            "local_burst1_event__naive_silence", seed_offset + 4,
        ),
        "burst_report_all_vs_periodic_report_all": _effect(
            groups, day_groups, "local_burst1_report_all__received_only",
            "periodic3_report_all__received_only", seed_offset + 5,
        ),
    }
    checks = {
        key: _passes(comparisons[key], config)
        for key in ("persistence_received_only", "persistence_naive_silence")
    }
    return aggregates, comparisons, checks


def run_hybrid_attribution_experiment(
    design_trace: BeijingPM25Trace,
    audit_trace: BeijingPM25Trace,
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    if (
        parent.get("decision") != config["parent"]["decision"]  # type: ignore[index]
        or parent.get("selected_candidate") != config["parent"]["selected_candidate"]  # type: ignore[index]
    ):
        raise ValueError("Beijing hybrid-attribution parent changed")
    ranges = _ranges(config)
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(config["task"]["pm25_quantum_ug_m3"])  # type: ignore[index]
    design = normalized(design_trace, model, quantum)
    audit = normalized(audit_trace, model, quantum)
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    graph = fit_residual_sensing_graph(
        design, model, *ranges["mechanism_fit"], neighborhood_size=6, sentinel_count=3,
    )
    if graph.sha256 != parent["sensing_graph"]["sha256"]:  # type: ignore[index]
        raise ValueError("Beijing hybrid-attribution sensing graph changed")
    scale = float(parent["calibration"]["local_burst1"]["threshold_scale"])  # type: ignore[index]
    selection_rows, selection_daily = _run_rows(
        design, model, trigger,
        _actions(design, trigger, graph, *ranges["mechanism_select"], scale), config,
    )
    selection = _summarize(selection_rows, selection_daily, config, 2026091001)
    audit_rows, audit_daily = _run_rows(
        audit, model, trigger,
        _actions(audit, trigger, graph, *ranges["consumed_audit"], scale), config,
    )
    audit_summary = _summarize(audit_rows, audit_daily, config, 2026091101)
    selection_aggregates, selection_comparisons, selection_checks = selection
    audit_aggregates, audit_comparisons, audit_checks = audit_summary
    passed = all(selection_checks.values()) and all(audit_checks.values())
    decision = (
        "BEIJING_LOCAL_PERSISTENCE_MECHANISM_SUPPORTED"
        if passed else "STOP_BEIJING_LOCAL_PERSISTENCE_MECHANISM"
    )
    return {
        "schema": "autorole.beijing_pm25_hybrid_attribution.result.v1",
        "decision": decision,
        "threshold_scale": scale,
        "sensing_graph_sha256": graph.sha256,
        "selection_rows": selection_rows,
        "selection_aggregates": selection_aggregates,
        "selection_comparisons": selection_comparisons,
        "selection_checks": selection_checks,
        "audit_rows": audit_rows,
        "audit_aggregates": audit_aggregates,
        "audit_comparisons": audit_comparisons,
        "audit_checks": audit_checks,
        "checks": {
            "selection_and_audit_received_only_persistence": bool(
                selection_checks["persistence_received_only"]
                and audit_checks["persistence_received_only"]
            ),
            "selection_and_audit_naive_silence_persistence": bool(
                selection_checks["persistence_naive_silence"]
                and audit_checks["persistence_naive_silence"]
            ),
            "all_decoder_pairs_exact": True,
            "fresh_year_reopened": False,
        },
        "boundaries": {
            "aggregate_iid_direct_star": True,
            "loss_label_oracle_admission_eligible": False,
            "new_threshold_or_dwell_selected": False,
            "native_radio_or_energy": False,
            "role_or_collaboration": False,
        },
    }


__all__ = [
    "ARM_SPECS", "DEFAULT_CONFIG", "EXPECTED_ARMS", "_passes",
    "load_hybrid_attribution_config", "run_hybrid_attribution_experiment",
]
