"""Five-minute Intel selector-by-decoder root-cause experiment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_event_rate_control import validation_logical_transmit_hotspot
from autorole.data.intel_freshness_health_factorial import _build_traces as freshness_traces
from autorole.data.intel_material_error_age import (
    fit_material_tolerances,
    material_error_age_metrics,
    metric_row,
)
from autorole.data.intel_receiver_belief import (
    build_receiver_belief_action,
    expected_delivery_probabilities,
    expected_transport_work_weights,
    fit_receiver_belief_calibration,
)
from autorole.data.intel_receiver_belief_factorial import _ensure_sink_local_trace
from autorole.data.intel_selector_decoder_attribution import (
    DECODERS,
    FOUR_HOUR_BLOCK_STEPS,
    SOURCE_TRACE_IDS,
    AttributionCell,
    AttributionTransport,
    NamedActionTrace,
    decode_no_loss_pair,
    run_selector_decoder_attribution,
    validate_transport_seeds,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_selector_decoder_attribution_v2.yaml")
PRIMARY_WORK_AXES = (
    "requested_network_reports", "logical_payload_bytes", "data_frame_bytes",
    "ack_frame_bytes", "tx_bytes", "rx_bytes", "hop_attempts", "retries",
    "listener_opportunity_units", "maximum_node_tx_bytes", "maximum_node_rx_bytes",
)


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonical selector-decoder value: {type(value).__name__}")


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_selector_decoder_attribution",
        value.get("schema_version") != 2,
        value.get("id") != "intel_selector_decoder_attribution_v2",
        value.get("output_json")
        != "outputs/p1r_intel/intel_selector_decoder_attribution_v2.json",
    )):
        raise ValueError("Intel selector-decoder experiment identity changed")
    inputs = value.get("inputs")
    matrix = value.get("matrix")
    receiver = value.get("receiver_mixture")
    metric = value.get("metric")
    selection = value.get("selection")
    boundaries = value.get("boundaries")
    if not all(isinstance(row, dict) for row in (
        inputs, matrix, receiver, metric, selection, boundaries,
    )):
        raise ValueError("Intel selector-decoder experiment sections changed")
    seeds = validate_transport_seeds(tuple(matrix.get("transport_seeds", ())))
    if any((
        inputs.get("source_config")
        != "configs/tasks/intel_event_load_feedback_frontier.yaml",
        inputs.get("trace_recipe_config")
        != "configs/tasks/intel_event_expected_value_frontier.yaml",
        int(inputs.get("horizon_minutes", -1)) != 5,
        tuple(inputs.get("fit_intervals", ())) != ("model_fit", "trigger_fit"),
        inputs.get("scored_interval") != "mechanism_select",
        tuple(inputs.get("forbidden_intervals", ())) != ("consumed_audit",),
        tuple(matrix.get("source_trace_ids", ())) != SOURCE_TRACE_IDS,
        tuple(matrix.get("decoders", ())) != DECODERS,
        int(matrix.get("aggregate_iid_rows", -1)) != len(seeds) * len(SOURCE_TRACE_IDS) * 2,
        matrix.get("include_one_seed_independent_no_loss_pair_per_source") is not True,
        int(matrix.get("no_loss_rows", -1)) != len(SOURCE_TRACE_IDS) * 2,
        receiver.get("mode") != "bounded_mixture",
        int(receiver.get("maximum_hypotheses", -1)) != 4,
        int(receiver.get("threshold_grid_quantiles", -1)) != 97,
        receiver.get("task_labels_used_for_fit") is not False,
        receiver.get("realized_transport_outcomes_used_for_actions") is not False,
        metric.get("primary") != "fit_q90_mean_age_weighted_excess_c_steps",
        float(metric.get("fit_tolerance_quantile", -1)) != 0.90,
        int(metric.get("paired_block_hours", -1)) != 4,
        int(metric.get("bootstrap_replicates", -1)) != 4000,
        tuple(selection.get("control_sources", ())) != SOURCE_TRACE_IDS[:3],
        selection.get("candidate_source") != SOURCE_TRACE_IDS[3],
        selection.get("work_feasibility_reference") != SOURCE_TRACE_IDS[0],
        float(selection.get("minimum_primary_gain", -1)) != 0.15,
        int(selection.get("minimum_positive_seeds_of_8", -1)) != 6,
        int(selection.get("minimum_positive_blocks_of_21", -1)) != 14,
        boundaries.get("every_decoder_pair_has_exact_action_transport_delivery_work_and_denominator") is not True,
        boundaries.get("design_diagnostic_does_not_open_or_select_on_consumed_audit") is not True,
        int(boundaries.get("numerical_threads", -1)) != 1,
    )):
        raise ValueError("Intel selector-decoder experiment boundary changed")
    return value


def load_selector_decoder_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel selector-decoder config must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel selector-decoder config must be UTF-8") from exc
    return _validate_config(value)


def load_selector_decoder_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    return load_selector_decoder_config_bytes(Path(path).read_bytes())


def _transport(source: Mapping[str, object]) -> AttributionTransport:
    return AttributionTransport(
        payload_bytes=int(source["measurement_payload_bytes"]),
        frame_overhead_bytes=int(source["frame_overhead_bytes"]),
        ack_bytes=int(source["ack_frame_bytes"]),
        bitrate_bps=int(source["bitrate_bps"]),
        propagation_delay_us=int(source["propagation_delay_us"]),
        ack_turnaround_us=int(source["ack_turnaround_us"]),
        retry_backoff_us=int(source["retry_backoff_us"]),
        deadline_us=int(source["deadline_us"]),
        max_retries=int(source["max_retries"]),
    )


def _build_sources(
    normalized: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    model,
    trigger_calibration,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    tolerance,
    tree,
    base_config: Mapping[str, object],
    recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> tuple[tuple[NamedActionTrace, ...], dict[str, object]]:
    validation = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model,
        trigger_calibration, static, "event_r20", budget_count=4,
    )
    hotspot = validation_logical_transmit_hotspot(
        validation, tree, EXPECTED_NODE_ROSTER,
    )
    controls, design = freshness_traces(
        normalized, observed, ranges["mechanism_select"], model,
        trigger_calibration, static, diagonal_static, tree, hotspot,
        recipe_config,
    )
    sink = EXPECTED_NODE_ROSTER.index(tree.root)
    periodic = _ensure_sink_local_trace(
        controls["periodic_k4__diagonal"], observed, sink,
    )
    joint = _ensure_sink_local_trace(
        controls["event_r20_joint_expected_value__diagonal"], observed, sink,
    )
    h12 = _ensure_sink_local_trace(
        controls["event_r20_joint_expected_value_h12__diagonal"], observed, sink,
    )
    retries = int(base_config["transport"]["max_retries"])
    probabilities = expected_delivery_probabilities(
        tree, EXPECTED_NODE_ROSTER, max_retries=retries,
    )
    weights = expected_transport_work_weights(
        tree, EXPECTED_NODE_ROSTER, max_retries=retries,
        data_frame_bytes=(
            int(base_config["transport"]["measurement_payload_bytes"])
            + int(base_config["transport"]["frame_overhead_bytes"])
        ),
        ack_bytes=int(base_config["transport"]["ack_frame_bytes"]),
    )
    receiver = experiment_config["receiver_mixture"]
    fitted = fit_receiver_belief_calibration(
        normalized, observed, ranges["trigger_fit"], model,
        trigger_calibration, tolerance, static,
        delivery_probabilities=probabilities,
        expected_work_weights=weights,
        mode=str(receiver["mode"]),
        maximum_hypotheses=int(receiver["maximum_hypotheses"]),
        threshold_grid_quantiles=int(receiver["threshold_grid_quantiles"]),
        local_sink_index=sink,
    )
    mixture = build_receiver_belief_action(
        normalized, observed, ranges["mechanism_select"], model, tolerance,
        delivery_probabilities=probabilities,
        mode=str(receiver["mode"]),
        maximum_hypotheses=int(receiver["maximum_hypotheses"]),
        threshold=fitted.threshold,
        local_sink_index=sink,
    )
    traces = (periodic, joint, h12, mixture)
    named = tuple(
        NamedActionTrace(name, trace) for name, trace in zip(SOURCE_TRACE_IDS, traces)
    )
    return named, {
        "action_sha256": {row.source_trace_id: row.trace.action_sha256 for row in named},
        "complete_trace_sha256": {row.source_trace_id: row.trace_sha256 for row in named},
        "reports": {row.source_trace_id: row.trace.reports for row in named},
        "receiver_mixture_calibration": asdict(fitted),
        "joint_price": design["joint_price"],
        "hotspot_node": hotspot.node_id,
    }


def _metric_detail(cell: AttributionCell, values, observed, model, tolerances) -> dict[str, object]:
    metrics = material_error_age_metrics(
        cell.decoded, values, observed, model, tolerances,
        block_steps=FOUR_HOUR_BLOCK_STEPS,
    )
    row = metric_row(metrics, "fit_q90")
    return {
        "blocks": row["blocks"],
        "per_node": row["per_node"],
        "material_fraction": row["material_fraction"],
        "p95_material_age_when_incorrect_steps": row[
            "p95_material_age_when_incorrect_steps"
        ],
        "maximum_material_age_steps": row["maximum_material_age_steps"],
    }


def _cell_row(cell: AttributionCell, seed: int | None, values, observed, model, tolerances) -> dict[str, object]:
    return {
        "transport_seed": seed,
        "source_trace_id": cell.source_trace_id,
        "trace_selector": cell.trace_selector,
        "decoder": cell.decoder,
        "cut": cell.cut,
        "mechanism_id": cell.mechanism_id,
        "source_action_sha256": cell.source_action_sha256,
        "source_trace_sha256": cell.source_trace_sha256,
        "packet_identity_sha256": cell.packet_identity_sha256,
        "delivered_selection_sha256": cell.delivered_selection_sha256,
        "transport_network_sha256": cell.transport_network_sha256,
        "full_mse": cell.full_mse,
        "full_denominator": cell.full_denominator,
        "q90_tolerance_c": cell.q90_tolerance_c,
        "q90_age_weighted_excess_c_steps": cell.q90_age_weighted_excess_c_steps,
        "q90_mean_material_age_all_observed_steps": cell.q90_mean_material_age_all_observed_steps,
        "q90_observed_cells": cell.q90_observed_cells,
        "requested_network_reports": cell.requested_network_reports,
        "root_local_report_uses": cell.root_local_report_uses,
        "work": None if cell.work is None else dict(cell.work),
        "mse_blocks": cell.decoded.summary["blocks"],
        "mse_per_node": cell.decoded.summary["per_node"],
        "q90_detail": _metric_detail(cell, values, observed, model, tolerances),
    }


def _arm(rows: Sequence[Mapping[str, object]], source: str, decoder: str) -> dict[str, object]:
    selected = [
        row for row in rows
        if row["source_trace_id"] == source and row["decoder"] == decoder
    ]
    if len(selected) != 8:
        raise ValueError("Intel selector-decoder arm is incomplete")
    return {
        "source_trace_id": source,
        "decoder": decoder,
        "mean_full_mse": float(np.mean([row["full_mse"] for row in selected])),
        "mean_q90_age_weighted_excess_c_steps": float(np.mean([
            row["q90_age_weighted_excess_c_steps"] for row in selected
        ])),
        "mean_material_age_all_observed_steps": float(np.mean([
            row["q90_mean_material_age_all_observed_steps"] for row in selected
        ])),
        "mean_work": {
            axis: float(np.mean([row["work"][axis] for row in selected]))
            for axis in selected[0]["work"]
        },
    }


def _bootstrap(left: np.ndarray, right: np.ndarray, repeats: int, seed: int) -> list[float]:
    if left.shape != right.shape or left.ndim != 1 or np.any(right <= 0):
        raise ValueError("Intel selector-decoder bootstrap input is invalid")
    generator = np.random.default_rng(seed)
    draws = generator.integers(0, len(left), size=(repeats, len(left)))
    gains = 1.0 - np.mean(left[draws], axis=1) / np.mean(right[draws], axis=1)
    return list(map(float, np.quantile(gains, (0.025, 0.975))))


def _comparison(
    rows: Sequence[Mapping[str, object]], candidate: tuple[str, str],
    reference: tuple[str, str], config: Mapping[str, object],
) -> dict[str, object]:
    keyed = {
        (int(row["transport_seed"]), str(row["source_trace_id"]), str(row["decoder"])): row
        for row in rows
    }
    seeds = validate_transport_seeds(config["matrix"]["transport_seeds"])
    pairs = [(keyed[(seed, *candidate)], keyed[(seed, *reference)]) for seed in seeds]
    metrics = {
        "full_mse": "full_mse",
        "q90_weighted": "q90_age_weighted_excess_c_steps",
        "mean_age": "q90_mean_material_age_all_observed_steps",
    }
    output = {}
    for index, (name, field) in enumerate(metrics.items()):
        left = np.asarray([pair[0][field] for pair in pairs], dtype=np.float64)
        right = np.asarray([pair[1][field] for pair in pairs], dtype=np.float64)
        block_gains = []
        for block in range(len(pairs[0][0]["mse_blocks"])):
            if name == "full_mse":
                left_sum = sum(float(row["mse_blocks"][block]["sse"]) for row, _ in pairs)
                right_sum = sum(float(row["mse_blocks"][block]["sse"]) for _, row in pairs)
            else:
                key = "weighted_excess_sum_c_steps" if name == "q90_weighted" else "age_sum"
                left_sum = sum(float(row["q90_detail"]["blocks"][block][key]) for row, _ in pairs)
                right_sum = sum(float(row["q90_detail"]["blocks"][block][key]) for _, row in pairs)
            block_gains.append(1.0 - left_sum / right_sum if right_sum > 0 else 0.0)
        output[name] = {
            "candidate_mean": float(left.mean()),
            "reference_mean": float(right.mean()),
            "relative_gain": float(1.0 - left.mean() / right.mean()),
            "seed_relative_gains": list(map(float, 1.0 - left / right)),
            "positive_seeds": int(np.sum(left < right)),
            "seed_bootstrap_95": _bootstrap(
                left, right, int(config["metric"]["bootstrap_replicates"]),
                int(config["metric"]["bootstrap_seed"]) + index,
            ),
            "positive_time_blocks": int(np.sum(np.asarray(block_gains) > 0.0)),
            "time_blocks": len(block_gains),
            "time_block_relative_gains": block_gains,
        }
    work = {}
    for axis in PRIMARY_WORK_AXES + (
        "deadline_failures", "p95_censored_latency_us",
    ):
        left = float(np.mean([row["work"][axis] for row, _ in pairs]))
        right = float(np.mean([row["work"][axis] for _, row in pairs]))
        work[axis] = {
            "candidate_mean": left,
            "reference_mean": right,
            "ratio": left / right if right else (1.0 if left == 0 else math.inf),
            "nonincrease": left <= right,
        }
    return {
        "candidate": {"source_trace_id": candidate[0], "decoder": candidate[1]},
        "reference": {"source_trace_id": reference[0], "decoder": reference[1]},
        "metrics": output,
        "work": work,
        "all_work_deadline_and_p95_nonincrease": all(row["nonincrease"] for row in work.values()),
    }


def _work_feasible(arm: Mapping[str, object], periodic: Mapping[str, object]) -> bool:
    return all(
        arm["mean_work"][axis] <= periodic["mean_work"][axis]
        for axis in PRIMARY_WORK_AXES + ("deadline_failures", "p95_censored_latency_us")
    )


def _evaluate(rows: Sequence[Mapping[str, object]], config: Mapping[str, object]) -> dict[str, object]:
    arms = {
        (source, decoder): _arm(rows, source, decoder)
        for source in SOURCE_TRACE_IDS for decoder in DECODERS
    }
    periodic = arms[(SOURCE_TRACE_IDS[0], "full")]
    controls = [
        key for key in arms
        if key[0] in SOURCE_TRACE_IDS[:3] and _work_feasible(arms[key], periodic)
    ]
    reference = min(controls, key=lambda key: (
        arms[key]["mean_q90_age_weighted_excess_c_steps"],
        arms[key]["mean_material_age_all_observed_steps"],
        arms[key]["mean_full_mse"],
        arms[key]["mean_work"]["requested_network_reports"], key,
    ))
    decoder_effects = {
        source: _comparison(rows, (source, "full"), (source, "diagonal"), config)
        for source in SOURCE_TRACE_IDS
    }
    candidate_comparisons = {
        decoder: _comparison(rows, (SOURCE_TRACE_IDS[3], decoder), reference, config)
        for decoder in DECODERS
    }
    rule = config["selection"]
    qualifications = {}
    for decoder, comparison in candidate_comparisons.items():
        metric = comparison["metrics"]
        checks = {
            "primary_gain": metric["q90_weighted"]["relative_gain"]
            >= float(rule["minimum_primary_gain"]),
            "mean_age_nonincrease": metric["mean_age"]["relative_gain"] >= 0.0,
            "full_mse_nonincrease": metric["full_mse"]["relative_gain"] >= 0.0,
            "positive_seeds": metric["q90_weighted"]["positive_seeds"]
            >= int(rule["minimum_positive_seeds_of_8"]),
            "positive_bootstrap_lower": metric["q90_weighted"]["seed_bootstrap_95"][0] > 0.0,
            "positive_time_blocks": metric["q90_weighted"]["positive_time_blocks"]
            >= int(rule["minimum_positive_blocks_of_21"]),
            "work_deadline_p95_nonincrease": comparison[
                "all_work_deadline_and_p95_nonincrease"
            ],
        }
        qualifications[decoder] = {**checks, "passes": all(checks.values())}
    reference_vs_periodic = _comparison(
        rows, reference, (SOURCE_TRACE_IDS[0], "full"), config,
    )
    all_full_mean_better = all(
        all(row["relative_gain"] > 0.0 for row in effect["metrics"].values())
        for effect in decoder_effects.values()
    )
    all_full_seedwise_better = all(
        all(row["relative_gain"] > 0.0 for row in effect["metrics"].values())
        and all(row["positive_seeds"] == 8 for row in effect["metrics"].values())
        for effect in decoder_effects.values()
    )
    any_candidate = any(row["passes"] for row in qualifications.values())
    return {
        "arm_summaries": [arms[key] for key in sorted(arms)],
        "work_feasible_control_arms": [
            {"source_trace_id": key[0], "decoder": key[1]} for key in sorted(controls)
        ],
        "strongest_whole_arm_reference": {
            "source_trace_id": reference[0], "decoder": reference[1],
        },
        "decoder_effects": decoder_effects,
        "reference_vs_periodic_full": reference_vs_periodic,
        "receiver_mixture_vs_reference": candidate_comparisons,
        "receiver_mixture_qualifications": qualifications,
        "full_decoder_mean_improves_every_source_metric": all_full_mean_better,
        "full_decoder_all_seed_improves_every_source_metric": all_full_seedwise_better,
        "receiver_mixture_supported": any_candidate,
        "decision": (
            "INTEL_DECODER_EFFECT_REORDERS_REFERENCE_RECEIVER_MIXTURE_SUPPORTED"
            if any_candidate else
            "INTEL_DECODER_EFFECT_REORDERS_REFERENCE_RECEIVER_MIXTURE_NOT_SUPPORTED"
        ),
    }


def run_intel_selector_decoder_experiment(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> dict[str, object]:
    """Run the frozen 5-minute design-only attribution matrix."""

    _validate_config(dict(experiment_config))
    source = base_config["source"]
    minutes = int(experiment_config["inputs"]["horizon_minutes"])
    expected = tuple(base_config["task"]["expected_node_roster"])
    tensor = build_wall_clock_node_tensor(
        readings, channels=(base_config["task"]["channel"],),
        bin_minutes=minutes,
        plausibility_bounds={
            base_config["task"]["channel"]: tuple(base_config["task"]["plausible_range"])
        },
        node_ids=tuple(map(int, expected)),
        start=source["model_fit"][0], end=source["mechanism_select"][1],
    )
    values3, mask3, timestamps, names, channels, clock = tensor
    if set(names) != set(expected) or tuple(channels) != (base_config["task"]["channel"],):
        raise ValueError("Intel selector-decoder tensor identity changed")
    order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
    values = values3[:, order, 0]
    observed = mask3[:, order, 0].astype(bool)
    ranges = {
        key: _indices(timestamps, source[key])
        for key in ("model_fit", "trigger_fit", "mechanism_select")
    }
    if timestamps[ranges["mechanism_select"][-1]] >= pd.Timestamp(source["consumed_audit"][0]):
        raise AssertionError("Intel selector-decoder experiment crossed into consumed audit")
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config,
    )
    tolerance = fit_material_tolerances(
        values, observed, ranges["model_fit"],
        (float(experiment_config["metric"]["fit_tolerance_quantile"]),),
    )
    tree = choose_etx_tree(
        parse_selected_prr_matrix(connectivity, expected),
        min_prr=float(base_config["routing"]["minimum_directed_prr"]),
        max_hops=4,
    )
    sources, action_design = _build_sources(
        normalized, observed, ranges, model, calibration, static,
        diagonal_static, tolerance[0], tree, base_config, recipe_config,
        experiment_config,
    )
    transport = _transport(base_config["transport"])
    seeds = validate_transport_seeds(experiment_config["matrix"]["transport_seeds"])
    namespace = f"intel_event_load_feedback_v1__{minutes}min"
    rows = []
    diagnostics = []
    for seed in seeds:
        result = run_selector_decoder_attribution(
            sources, raw_values=values, observed=observed, model=model,
            calibration=calibration, tree=tree, node_ids=expected,
            fit_availability=availability, tolerances=tolerance,
            transport=transport, transport_seed=seed,
            outcome_namespace=namespace, block_steps=FOUR_HOUR_BLOCK_STEPS,
            include_no_loss=False,
        )
        diagnostics.append(result.diagnostic_sha256)
        for pair in result.transport_pairs:
            rows.extend((
                _cell_row(pair.full, seed, values, observed, model, tolerance),
                _cell_row(pair.diagonal, seed, values, observed, model, tolerance),
            ))
    no_loss_rows = []
    for source_trace in sources:
        pair = decode_no_loss_pair(
            source_trace, raw_values=values, observed=observed, model=model,
            tree=tree, node_ids=expected, tolerances=tolerance,
            block_steps=FOUR_HOUR_BLOCK_STEPS,
            payload_bytes=transport.payload_bytes,
        )
        no_loss_rows.extend((
            _cell_row(pair.full, None, values, observed, model, tolerance),
            _cell_row(pair.diagonal, None, values, observed, model, tolerance),
        ))
    if len(rows) != int(experiment_config["matrix"]["aggregate_iid_rows"]):
        raise AssertionError("Intel selector-decoder transport row count changed")
    evaluation = _evaluate(rows, experiment_config)
    return {
        "schema": "autorole.intel_selector_decoder_attribution_result.v2",
        "decision": evaluation["decision"],
        "clock_metadata": clock,
        "boundaries": dict(experiment_config["boundaries"]),
        "model": {
            "alpha": model.alpha,
            "bias": model.bias,
            "fit_pairs": model.fit_pairs,
            "process_variance_by_node": list(map(float, np.diag(model.process_covariance))),
            "measurement_variance_by_node": list(map(float, model.measurement_variance)),
        },
        "tolerance": asdict(tolerance[0]),
        "tree": {"root": tree.root, "parent_edges": [list(row) for row in tree.parent_edges]},
        "action_design": action_design,
        "transport": asdict(transport),
        "transport_diagnostic_sha256": diagnostics,
        "rows": rows,
        "no_loss_rows": no_loss_rows,
        "evaluation": evaluation,
    }


__all__ = [
    "DEFAULT_CONFIG",
    "canonical_config_sha256",
    "load_selector_decoder_config",
    "load_selector_decoder_config_bytes",
    "run_intel_selector_decoder_experiment",
]
