"""Parallel detector and reporting root-cause matrix for native Orebro release onset."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import Orebro3DSENData, OrebroExperiment
from autorole.data.orebro_release_detection_config import SCHEMA
from autorole.data.orebro_release_detection_models import (
    DetectorSpec,
    causal_detector_scores,
    detector_roster,
    standardized_feature_trace,
)


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _case_scores(
    experiments: Mapping[int, OrebroExperiment],
    experiment_ids: Iterable[int],
    spec: DetectorSpec,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for experiment_id in experiment_ids:
        trace = standardized_feature_trace(experiments[experiment_id], spec, config)
        for start in config["episodes"]["monitoring_start_blocks"]:
            rows.append({
                "experiment_id": int(experiment_id),
                "monitoring_start_block": int(start),
                "scores": causal_detector_scores(
                    trace, spec, config, monitoring_start_block=int(start)
                ),
                "feature_trace_sha256": trace.trace_sha256,
            })
    return rows


def _observed_scores(
    row: Mapping[str, Any], mode: str, nodes: tuple[int, ...], k: int
) -> np.ndarray:
    scores = np.asarray(row["scores"])
    if mode == "all_node_local_first_crossing_alarm":
        return np.max(scores, axis=1)
    if mode == "greedy_train_static_k_local_alarm":
        if not nodes:
            raise ValueError("static Orebro alarm requires at least one node")
        return np.max(scores[:, nodes], axis=1)
    if mode == "deterministic_round_robin_k_current_score":
        return np.asarray([
            np.max(scores[step, [(step * k + offset) % scores.shape[1] for offset in range(k)]])
            for step in range(len(scores))
        ])
    if mode == "no_alarm":
        return np.zeros(len(scores), dtype=np.float64)
    raise ValueError(f"unsupported Orebro reporting arm: {mode}")


def fit_zero_false_threshold(
    rows: Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    mode: str,
    nodes: tuple[int, ...] = (),
) -> float:
    release = int(config["episodes"]["release_start_block"])
    k = int(config["reporting"]["reporter_budget_k"])
    maxima = []
    for row in rows:
        stop = release - int(row["monitoring_start_block"])
        observed = _observed_scores(row, mode, nodes, k)
        if stop <= 0 or stop > len(observed):
            raise ValueError("Orebro fit case lacks a pre-release monitoring interval")
        maxima.append(float(np.max(observed[:stop])))
    if not maxima or not np.all(np.isfinite(maxima)):
        raise ValueError("Orebro threshold fit rows are empty or invalid")
    return float(np.nextafter(max(maxima), np.inf))


def evaluate_cases(
    rows: Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    mode: str,
    threshold: float,
    nodes: tuple[int, ...] = (),
) -> list[dict[str, Any]]:
    release = int(config["episodes"]["release_start_block"])
    block_seconds = int(config["episodes"]["block_seconds"])
    censor = float(config["metrics"]["miss_censor_s"])
    k = int(config["reporting"]["reporter_budget_k"])
    payload = int(config["reporting"]["payload_bytes_per_report"])
    output = []
    for row in rows:
        start = int(row["monitoring_start_block"])
        scores = np.asarray(row["scores"])
        observed = _observed_scores(row, mode, nodes, k)
        hit = np.flatnonzero(observed >= threshold) if mode != "no_alarm" else np.empty(0, int)
        first = int(hit[0]) if len(hit) else None
        release_offset = release - start
        false_alarm = first is not None and first < release_offset
        miss = first is None
        if false_alarm or miss:
            delay = None
            loss = censor
        else:
            delay = float((start + first + 1 - release) * block_seconds)
            loss = delay
        if mode in {
            "all_node_local_first_crossing_alarm", "greedy_train_static_k_local_alarm"
        }:
            selected = np.arange(scores.shape[1]) if not nodes else np.asarray(nodes)
            reports = int(np.count_nonzero(scores[first, selected] >= threshold)) if first is not None else 0
        elif mode == "deterministic_round_robin_k_current_score":
            reports = k * ((first + 1) if first is not None else len(scores))
        else:
            reports = 0
        output.append({
            "experiment_id": int(row["experiment_id"]),
            "monitoring_start_block": start,
            "release_offset_blocks": release_offset,
            "first_alarm_relative_block": first,
            "false_alarm": bool(false_alarm),
            "miss": bool(miss),
            "detection_delay_s": delay,
            "decision_loss_s": float(loss),
            "attempted_reports": reports,
            "report_payload_bytes": reports * payload,
            "feature_trace_sha256": row["feature_trace_sha256"],
        })
    return output


def _aggregate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    items = tuple(rows)
    if not items:
        raise ValueError("Orebro detection aggregate requires rows")
    false_count = sum(bool(row["false_alarm"]) for row in items)
    miss_count = sum(bool(row["miss"]) for row in items)
    delays = [float(row["detection_delay_s"]) for row in items if row["detection_delay_s"] is not None]
    return {
        "case_count": len(items),
        "mean_decision_loss_s": float(np.mean([row["decision_loss_s"] for row in items])),
        "false_alarm_count": false_count,
        "false_alarm_rate": float(false_count / len(items)),
        "miss_count": miss_count,
        "miss_rate": float(miss_count / len(items)),
        "mean_detected_delay_s": float(np.mean(delays)) if delays else None,
        "maximum_detected_delay_s": float(np.max(delays)) if delays else None,
        "attempted_reports": int(sum(int(row["attempted_reports"]) for row in items)),
        "report_payload_bytes": int(sum(int(row["report_payload_bytes"]) for row in items)),
    }


def _spec_cross_validation(
    experiments: Mapping[int, OrebroExperiment],
    train_ids: tuple[int, ...],
    spec: DetectorSpec,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    cases = _case_scores(experiments, train_ids, spec, config)
    folds = []
    held_rows = []
    for held in train_ids:
        fit_rows = [row for row in cases if row["experiment_id"] != held]
        test_rows = [row for row in cases if row["experiment_id"] == held]
        threshold = fit_zero_false_threshold(
            fit_rows, config, mode="all_node_local_first_crossing_alarm"
        )
        evaluated = evaluate_cases(
            test_rows,
            config,
            mode="all_node_local_first_crossing_alarm",
            threshold=threshold,
        )
        held_rows.extend(evaluated)
        folds.append({
            "held_experiment_id": held,
            "fit_experiment_ids": [item for item in train_ids if item != held],
            "threshold": threshold,
            "held": _aggregate(evaluated),
        })
    aggregate = _aggregate(held_rows)
    aggregate["compute_proxy_ops"] = int(
        spec.compute_factor * 27 * sum(len(row["scores"]) for row in cases)
    )
    return {"spec": spec.identity, "aggregate": aggregate, "folds": folds}


def _greedy_static_nodes(
    train_cases: list[dict[str, Any]], config: Mapping[str, Any]
) -> tuple[tuple[int, ...], float, dict[str, Any], list[dict[str, Any]]]:
    k = int(config["reporting"]["reporter_budget_k"])
    selected: list[int] = []
    trace = []
    for position in range(k):
        options = []
        for node in range(27):
            if node in selected:
                continue
            nodes = tuple(sorted((*selected, node)))
            threshold = fit_zero_false_threshold(
                train_cases,
                config,
                mode="greedy_train_static_k_local_alarm",
                nodes=nodes,
            )
            evaluated = evaluate_cases(
                train_cases,
                config,
                mode="greedy_train_static_k_local_alarm",
                threshold=threshold,
                nodes=nodes,
            )
            summary = _aggregate(evaluated)
            key = (
                summary["mean_decision_loss_s"],
                summary["false_alarm_rate"],
                summary["miss_rate"],
                summary["attempted_reports"],
                node,
            )
            options.append((key, node, nodes, threshold, summary))
        best = min(options, key=lambda item: item[0])
        selected.append(best[1])
        trace.append({
            "position": position,
            "added_node": best[1],
            "selected_nodes": list(best[2]),
            "threshold": best[3],
            "train": best[4],
        })
    nodes = tuple(sorted(selected))
    threshold = fit_zero_false_threshold(
        train_cases, config, mode="greedy_train_static_k_local_alarm", nodes=nodes
    )
    evaluated = evaluate_cases(
        train_cases,
        config,
        mode="greedy_train_static_k_local_alarm",
        threshold=threshold,
        nodes=nodes,
    )
    return nodes, threshold, _aggregate(evaluated), trace


def _arm(
    name: str,
    cases: list[dict[str, Any]],
    config: Mapping[str, Any],
    threshold: float,
    nodes: tuple[int, ...] = (),
) -> dict[str, Any]:
    rows = evaluate_cases(cases, config, mode=name, threshold=threshold, nodes=nodes)
    by_experiment = []
    for experiment_id in sorted({int(row["experiment_id"]) for row in rows}):
        by_experiment.append({
            "experiment_id": experiment_id,
            **_aggregate(row for row in rows if row["experiment_id"] == experiment_id),
        })
    return {
        "name": name,
        "threshold": float(threshold) if np.isfinite(threshold) else None,
        "static_nodes": list(nodes),
        "aggregate": _aggregate(rows),
        "by_experiment": by_experiment,
        "case_rows": rows,
    }


def _gate(candidate: Mapping[str, Any], reference: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    cand = candidate["aggregate"]
    ref = reference["aggregate"]
    gain = float((ref["mean_decision_loss_s"] - cand["mean_decision_loss_s"]) / ref["mean_decision_loss_s"])
    ref_by = {row["experiment_id"]: row for row in reference["by_experiment"]}
    gains = []
    for row in candidate["by_experiment"]:
        baseline = ref_by[row["experiment_id"]]
        gains.append({
            "experiment_id": row["experiment_id"],
            "gain": float(
                (baseline["mean_decision_loss_s"] - row["mean_decision_loss_s"])
                / baseline["mean_decision_loss_s"]
            ),
        })
    task_pass = bool(
        gain >= config["gate"]["minimum_consumed_validation_mean_task_gain"]
        and sum(row["gain"] > 0.0 for row in gains)
        >= config["gate"]["minimum_positive_validation_experiments"]
        and cand["false_alarm_rate"] <= ref["false_alarm_rate"]
        and cand["miss_rate"] <= ref["miss_rate"]
    )
    report_pass = bool(cand["report_payload_bytes"] <= ref["report_payload_bytes"])
    return {
        "candidate": candidate["name"],
        "reference": reference["name"],
        "mean_task_gain": gain,
        "by_experiment_task_gain": gains,
        "task_gate_pass": task_pass,
        "report_work_gate_pass": report_pass,
        "overall_gate_pass": bool(task_pass and report_pass),
        "decision": "PASS" if task_pass and report_pass else "STOP",
    }


def run_orebro_release_detection_root_cause(
    data: Orebro3DSENData, config: Mapping[str, Any]
) -> dict[str, Any]:
    experiments = {item.condition.experiment_id: item for item in data.experiments}
    split = config["split"]
    opened = set(split["quality_checked_train_experiments"]) | set(
        split["pre_release_value_hold_stress_experiments"]
    ) | set(split["consumed_validation_experiments"])
    if set(experiments) != opened or set(data.unopened_experiment_ids) != {4, 10}:
        raise ValueError("Orebro release matrix received the wrong partition")
    train_ids = tuple(split["quality_checked_train_experiments"])
    roster = detector_roster(config)
    cross_validation = [
        _spec_cross_validation(experiments, train_ids, spec, config) for spec in roster
    ]
    selected_cv = min(cross_validation, key=lambda row: (
        row["aggregate"]["mean_decision_loss_s"],
        row["aggregate"]["false_alarm_rate"],
        row["aggregate"]["miss_rate"],
        row["aggregate"]["compute_proxy_ops"],
        row["spec"],
    ))
    selected_spec = next(spec for spec in roster if spec.identity == selected_cv["spec"])
    train_cases = _case_scores(experiments, train_ids, selected_spec, config)
    validation_cases = _case_scores(
        experiments, split["consumed_validation_experiments"], selected_spec, config
    )
    candidate_threshold = fit_zero_false_threshold(
        train_cases, config, mode="all_node_local_first_crossing_alarm"
    )
    static_nodes, static_threshold, static_train, static_trace = _greedy_static_nodes(
        train_cases, config
    )
    round_threshold = fit_zero_false_threshold(
        train_cases, config, mode="deterministic_round_robin_k_current_score"
    )
    train_arms = {
        "greedy_train_static_k_local_alarm": static_train,
        "deterministic_round_robin_k_current_score": _aggregate(evaluate_cases(
            train_cases,
            config,
            mode="deterministic_round_robin_k_current_score",
            threshold=round_threshold,
        )),
        "no_alarm": _aggregate(evaluate_cases(
            train_cases, config, mode="no_alarm", threshold=float("inf")
        )),
    }
    reference_name = min(train_arms, key=lambda name: (
        train_arms[name]["mean_decision_loss_s"],
        train_arms[name]["report_payload_bytes"],
        config["reporting"]["controls"].index(name),
    ))
    validation_arms = [
        _arm(
            "all_node_local_first_crossing_alarm",
            validation_cases,
            config,
            candidate_threshold,
        ),
        _arm(
            "greedy_train_static_k_local_alarm",
            validation_cases,
            config,
            static_threshold,
            static_nodes,
        ),
        _arm(
            "deterministic_round_robin_k_current_score",
            validation_cases,
            config,
            round_threshold,
        ),
        _arm("no_alarm", validation_cases, config, float("inf")),
    ]
    by_name = {arm["name"]: arm for arm in validation_arms}
    gate = _gate(
        by_name["all_node_local_first_crossing_alarm"], by_name[reference_name], config
    )
    stress_cases = _case_scores(
        experiments, split["pre_release_value_hold_stress_experiments"], selected_spec, config
    )
    stress = _arm(
        "all_node_local_first_crossing_alarm", stress_cases, config, candidate_threshold
    )
    if gate["task_gate_pass"] and not gate["report_work_gate_pass"]:
        decision = "PROMOTE_TASK_OPPORTUNITY_REWORK_DUPLICATE_ALARM_COST"
    elif gate["overall_gate_pass"]:
        decision = "PROMOTE_NATIVE_RELEASE_REPORTING"
    else:
        decision = "REWORK_OR_CLOSE_NATIVE_RELEASE_DETECTION_AFTER_ROOT_CAUSE"
    return {
        "schema": SCHEMA,
        "parallel_detector_specs": len(roster),
        "cross_validation": cross_validation,
        "selected_detector": {
            "identity": selected_spec.identity,
            "feature": selected_spec.feature,
            "bout_threshold_ppm_per_s": selected_spec.bout_threshold_ppm_per_s,
            "detector": selected_spec.detector,
            "parameter": selected_spec.parameter,
            "cross_validation": selected_cv["aggregate"],
            "full_train_candidate_threshold": candidate_threshold,
        },
        "static_selection": {
            "nodes": list(static_nodes),
            "threshold": static_threshold,
            "greedy_trace": static_trace,
        },
        "train_arm_selection": {"arms": train_arms, "selected_reference": reference_name},
        "consumed_validation": {"arms": validation_arms, "gate": gate},
        "flagged_data_quality_stress": {
            "used_for_selection_or_gate": False,
            "arm": stress,
        },
        "matrix_identity_sha256": _digest({
            "specs": [spec.identity for spec in roster],
            "train": list(train_ids),
            "validation": split["consumed_validation_experiments"],
            "starts": config["episodes"]["monitoring_start_blocks"],
        }),
        "decision": decision,
        "claim_boundary": (
            "Exploratory native-data task/reporting evidence only; report counts are abstract "
            "attempted one-byte payloads, not radio, energy, latency, active sensing, learner, or role evidence."
        ),
    }


__all__ = [
    "evaluate_cases",
    "fit_zero_false_threshold",
    "run_orebro_release_detection_root_cause",
]
