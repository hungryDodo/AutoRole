"""Strict, compact configuration loader for the Intel aggregate-link pilot."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.intel_event_attribution import REFERENCE_SELECTORS


DEFAULT_CONFIG = Path("configs/tasks/intel_event_aggregate_link_frontier.yaml")
EXPECTED_NODE_ROSTER = (
    "22", "48", "47", "7", "21", "45", "28", "20", "31", "46",
    "18", "23", "35", "38", "44", "36", "37", "24", "26", "25",
)
RANGE_KEYS = ("model_fit", "trigger_fit", "mechanism_select", "consumed_audit")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _same(section: Mapping[str, object], expected: Mapping[str, object]) -> bool:
    return all(section.get(key) == value for key, value in expected.items())


def load_intel_event_link_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict) or not _same(value, {
        "schema": "autorole.intel_event_aggregate_link_frontier",
        "schema_version": 1,
        "id": "intel_event_aggregate_link_frontier_v1",
        "output_json": "outputs/p1r_intel/intel_event_aggregate_link_frontier_v1.json",
    }):
        raise ValueError("Intel aggregate-link identity changed")

    parent = value.get("parent", {})
    if not isinstance(parent, dict) or not _same(parent, {
        "evidence_id": "autorole-p1r-intel-event-selector-decoder-attribution-v1-20260904",
        "raw_result": "outputs/p1r_intel/intel_event_selector_decoder_attribution_v1.json",
        "raw_sha256": "5fdf8e594b0023cc90f0b8331cce93d3634f7d1423b0efb3bfdd962bfe4fa2e9",
        "config": "configs/tasks/intel_event_selector_decoder_attribution.yaml",
        "config_sha256": "60bd50565cedec4b21ef5665fbc80ec58611d71ccdf83579b941cc9aa1a39e9f",
    }):
        raise ValueError("Intel aggregate-link parent changed")

    source = value.get("source", {})
    ranges = [tuple(source.get(key, ())) for key in RANGE_KEYS]
    if not isinstance(source, dict) or not _same(source, {
        "dataset_id": "intel_lab",
        "data_relative_to_root": "intel_lab_data/data.txt",
        "data_sha256": "21d156880db48eb140390beffc18b017282777cdc41e30e665072544ecf0913e",
        "coordinates_relative_to_root": "intel_lab_data/mote_locs.txt",
        "coordinates_sha256": "3865c0263110c24c40e3377690cecaa552e0575cf56cdb9f5f8bd17130b6bf04",
        "coordinate_units": "meters_relative_to_upper_right_lab_corner",
        "connectivity_relative_to_root": "intel_lab_data/connectivity.txt",
        "connectivity_sha256": "267a2bf3fcfb911df7e6746a9aee38bfbdd124caa566e05d2466d8a11666a6d8",
        "connectivity_semantics": "published_whole_deployment_asymmetric_aggregate_prr_not_packet_trace",
        "historical_source_fully_inspected": True,
    }) or any(
        len(bounds) != 2
        or datetime.fromisoformat(bounds[0]) >= datetime.fromisoformat(bounds[1])
        for bounds in ranges
    ) or any(ranges[index][1] > ranges[index + 1][0] for index in range(3)):
        raise ValueError("Intel aggregate-link source changed")

    task = value.get("task", {})
    if not isinstance(task, dict) or not _same(task, {
        "channel": "temperature",
        "transform": "identity",
        "plausible_range": [-10.0, 60.0],
        "native_unit": "degC",
        "node_count": 20,
        "expected_node_roster": list(EXPECTED_NODE_ROSTER),
        "bin_minutes": [5, 15],
        "target": "next_bin_value_at_every_observed_node",
        "all_available_nodes_sense": True,
        "state_resets_at_each_declared_interval": True,
    }):
        raise ValueError("Intel aggregate-link task changed")

    model = value.get("model", {})
    if not isinstance(model, dict) or not _same(model, {
        "dynamics": "one_shared_train_fitted_scalar_AR1",
        "covariance_shrinkage": 0.15,
        "measurement_variance_fraction": 0.05,
        "minimum_variance": 1.0e-6,
        "minimum_pairs": 32,
        "loss_weighted_silence": "train_availability_and_aggregate_path_probability_moment_match",
    }):
        raise ValueError("Intel aggregate-link model changed")

    routing = value.get("routing", {})
    if not isinstance(routing, dict) or not _same(routing, {
        "path_metric": "bidirectional_etx_sum_1_over_forward_times_reverse_prr",
        "minimum_directed_prr": 0.10,
        "maximum_hops": [3, 4],
        "root_selection": "minimum_total_then_worst_etx_depth_and_node_id",
        "selected_on_public_aggregate_only": True,
    }):
        raise ValueError("Intel aggregate-link routing changed")

    transport = value.get("transport", {})
    if not isinstance(transport, dict) or not _same(transport, {
        "outcome_semantics": "keyed_aggregate_iid_sensitivity_not_native_time_varying_radio_trace",
        "outcome_namespace_rule": "fixed_protocol_plus_bin_minutes_and_absolute_data_step",
        "transport_seed": 2026090401,
        "measurement_payload_bytes": 2,
        "frame_overhead_bytes": 9,
        "ack_frame_bytes": 4,
        "bitrate_bps": 250000,
        "propagation_delay_us": 1,
        "ack_turnaround_us": 192,
        "retry_backoff_us": 320,
        "deadline_us": 100000,
        "retry_counts": [0, 1],
        "per_hop_ack": True,
        "end_to_end_source_feedback": False,
        "no_queue_collision_or_interference_model": True,
    }):
        raise ValueError("Intel aggregate-link transport changed")

    matrix = value.get("matrix", {})
    if not isinstance(matrix, dict) or not _same(matrix, {
        "reference_selectors": list(REFERENCE_SELECTORS),
        "deployable_reference_selectors": [
            "periodic_k4", "static_information_k4", "static_diagonal_information_k4",
        ],
        "event_trace_variants": [
            "event_r20", "event_r20_hb4", "event_r20_hb8", "event_r20_hb12",
            "event_r20_etx_penalty",
        ],
        "heartbeat_max_ages": [4, 8, 12],
        "etx_penalty": "max_one_and_source_path_etx_over_median_nonroot_path_etx",
        "decoders": ["full", "diagonal"],
        "silence_diagnostics": [
            "reliable_true_silence", "lossy_naive_silence",
            "loss_weighted_silence", "privileged_true_loss_label",
        ],
        "expected_reference_mechanisms": 20,
        "expected_event_mechanisms": 19,
        "expected_rows_per_route_and_phase": 39,
        "expected_total_rows": 312,
    }):
        raise ValueError("Intel aggregate-link matrix changed")

    selection, work = value.get("selection", {}), value.get("work", {})
    decision, limits = value.get("decision", {}), value.get("limits", {})
    if not all(isinstance(section, dict) for section in (selection, work, decision, limits)):
        raise ValueError("Intel aggregate-link decision sections changed")
    if not _same(selection, {
        "route": "minimum_validation_full_mse_of_each_routes_strongest_deployable_reference",
        "reference": "minimum_validation_full_mse_whole_deployable_reference_on_selected_route",
        "candidate": "minimum_validation_full_mse_work_feasible_deployable_event_or_task_best_if_none",
        "no_consumed_audit_reselection": True,
    }) or tuple(work.get("primary_nonincrease_axes", ())) != (
        "requested_network_reports", "logical_payload_bytes", "data_frame_bytes",
        "ack_frame_bytes", "tx_bytes", "rx_bytes", "hop_attempts", "retries",
        "listener_opportunity_units", "maximum_node_tx_bytes", "maximum_node_rx_bytes",
    ) or not _same(work, {
        "separate_guards": ["deadline_failure_rate", "p95_censored_latency_us"],
        "fixed_silence_listener_semantics": "every_source_path_data_and_ack_receive_opportunity_each_step",
        "received_only_listener_semantics": "optimistic_active_frame_lower_bound",
        "values_are_not_measured_energy": True,
    }) or not _same(decision, {
        "minimum_relative_full_gain": 0.15,
        "minimum_relative_common_unreported_gain": 0.15,
        "minimum_native_rmse_reduction": 0.05,
        "require_positive_paired_interval": True,
        "require_both_horizons": True,
        "require_all_primary_work_axes_nonincrease": True,
        "require_failure_and_latency_nonincrease": True,
    }) or not _same(limits, {
        "consumed_source_root_cause_only": True,
        "open_loop_sender_actions_no_end_to_end_feedback_claim": True,
        "aggregate_link_sensitivity_not_native_radio_evidence": True,
        "current_availability_references_are_diagnostic_only": True,
        "no_fresh_learner_role_energy_firmware_hardware_or_ui_claim": True,
        "maximum_matrix_rows": 312,
        "numerical_threads": 1,
    }):
        raise ValueError("Intel aggregate-link decision boundary changed")
    return value


__all__ = ["DEFAULT_CONFIG", "EXPECTED_NODE_ROSTER", "RANGE_KEYS", "load_intel_event_link_config"]
