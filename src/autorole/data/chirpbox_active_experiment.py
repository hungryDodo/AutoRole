"""Development-only ChirpBox selector/decoder root-cause experiment."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT, load_chirpbox_task
from autorole.data.chirpbox_active_factorial import (
    ActiveActionTrace,
    FactorialMonitoringRun,
    build_action_trace,
    decode_action_trace,
    factorial_identity,
    fit_age_exponent,
    fit_spatial_decoder,
)
from autorole.data.chirpbox_active_monitoring import _off_diagonal, fit_link_dynamics


ACTION_SELECTORS = (
    "fit_static", "cyclic", "oldest", "uncertainty", "innovation_age",
    "innovation_sqrt_age", "route_voi", "oracle_mse", "oracle_route",
)
DECODERS = ("hold", "ar1", "spatial_ar")
LEGACY_SELECTORS = ("fit_static", "cyclic", "oldest", "uncertainty", "innovation_age")


def load_experiment_config(path: str | Path) -> dict[str, object]:
    value = load_chirpbox_task(Path(path))
    row = value.get("root_cause_factorial", {})
    if any((
        row.get("output_json")
        != "outputs/p1r_chirpbox/chirpbox_active_monitoring_root_cause_v1.json",
        float(row.get("fit_train_fraction", -1)) != 0.7,
        tuple(row.get("age_exponent_candidates", ())) != (0.0, 0.5, 1.0),
        tuple(row.get("spatial_covariance_shrinkages", ()))
        != (0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
        tuple(row.get("action_selectors", ())) != ACTION_SELECTORS,
        tuple(row.get("decoders", ())) != DECODERS,
        row.get("route_voi", {}).get("antithetic_samples") != 32,
        row.get("route_voi", {}).get("public_seed") != 2_026_090_501,
        row.get("chronological_block_steps") != 24,
        row.get("paired_block_bootstrap_replicates") != 4000,
        row.get("paired_block_bootstrap_seed") != 2_026_090_502,
        float(row.get("minimum_opportunity_gain", -1)) != 0.15,
        float(row.get("minimum_positive_blocks_fraction", -1)) != 0.8,
    )):
        raise ValueError("ChirpBox root-cause factorial changed")
    return value


def _phase(trace: ChirpBoxTrace, phase: str) -> ChirpBoxTrace:
    selected = np.asarray([value == phase for value in trace.phases])
    if not np.any(selected):
        raise ValueError(f"missing ChirpBox phase: {phase}")
    return ChirpBoxTrace(
        timestamps_utc=trace.timestamps_utc[selected],
        local_times=tuple(np.asarray(trace.local_times)[selected]),
        phases=tuple(np.asarray(trace.phases)[selected]),
        temperatures_c=trace.temperatures_c[selected],
        prr_receiver_by_transmitter=trace.prr_receiver_by_transmitter[selected],
        metadata=trace.metadata,
    )


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _run_row(run: FactorialMonitoringRun, action: ActiveActionTrace) -> dict[str, object]:
    return {
        "selector": run.selector,
        "decoder": run.decoder,
        "selection_decoder": action.selection_decoder,
        "admission_eligible": run.admission_eligible,
        "action_sha256": run.action_sha256,
        "action_parameters": action.parameters,
        "summary": run.summary,
    }


def _cell(
    runs: Mapping[tuple[str, str], FactorialMonitoringRun], selector: str, decoder: str,
) -> FactorialMonitoringRun:
    try:
        return runs[(selector, decoder)]
    except KeyError as error:
        raise ValueError(f"missing factorial cell: {selector}/{decoder}") from error


def _best(
    runs: Mapping[tuple[str, str], FactorialMonitoringRun],
    selectors: tuple[str, ...], metric: str,
) -> FactorialMonitoringRun:
    fields = {
        "mse": lambda run: float(run.summary["full_directed_prr_mse"]),
        "route": lambda run: float(run.summary["route_reliability_regret"]),
    }
    return min(
        (_cell(runs, selector, decoder) for selector in selectors for decoder in DECODERS),
        key=lambda run: (fields[metric](run), run.selector, run.decoder),
    )


def _block_comparison(
    candidate: FactorialMonitoringRun,
    reference: FactorialMonitoringRun,
    *,
    field: str,
    block_steps: int,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    left = candidate.mse_by_step if field == "mse" else candidate.route_regret_by_step
    right = reference.mse_by_step if field == "mse" else reference.route_regret_by_step
    if left.shape != right.shape or np.any(right < 0):
        raise ValueError("invalid paired ChirpBox comparison")
    slices = tuple(slice(start, min(start + block_steps, len(left))) for start in range(0, len(left), block_steps))
    left_sum = np.asarray([np.sum(left[item]) for item in slices])
    right_sum = np.asarray([np.sum(right[item]) for item in slices])
    block_gain = np.asarray([
        1.0 - a / b if b > 0 else (0.0 if a == 0 else -math.inf)
        for a, b in zip(left_sum, right_sum, strict=True)
    ])
    generator = np.random.default_rng(seed)
    sampled = generator.integers(0, len(slices), size=(repeats, len(slices)))
    sampled_left = np.sum(left_sum[sampled], axis=1)
    sampled_right = np.sum(right_sum[sampled], axis=1)
    sampled_ratio = np.ones(repeats, dtype=np.float64)
    np.divide(sampled_left, sampled_right, out=sampled_ratio, where=sampled_right > 0)
    sampled_ratio[(sampled_right == 0) & (sampled_left > 0)] = math.inf
    sampled_gain = 1.0 - sampled_ratio
    total_left, total_right = float(np.sum(left)), float(np.sum(right))
    relative_gain = (
        1.0 - total_left / total_right if total_right > 0
        else (0.0 if total_left == 0 else -math.inf)
    )
    return {
        "candidate": {"selector": candidate.selector, "decoder": candidate.decoder},
        "reference": {"selector": reference.selector, "decoder": reference.decoder},
        "candidate_mean": float(np.mean(left)),
        "reference_mean": float(np.mean(right)),
        "relative_gain": relative_gain,
        "positive_steps": int(np.sum(left < right)),
        "steps": len(left),
        "positive_blocks": int(np.sum(block_gain > 0)),
        "blocks": len(slices),
        "block_relative_gains": block_gain.tolist(),
        "paired_block_bootstrap_95": np.quantile(sampled_gain, (0.025, 0.975)).tolist(),
    }


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=np.float64)
    result[order] = np.arange(len(values), dtype=np.float64)
    return result


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left - np.mean(left)
    right = right - np.mean(right)
    denominator = math.sqrt(float(np.dot(left, left) * np.dot(right, right)))
    return 0.0 if denominator == 0 else float(np.dot(left, right) / denominator)


def _information_audit(
    trace: ChirpBoxTrace,
    dynamics,
    action: ActiveActionTrace,
    initial_matrix: np.ndarray,
    initial_temperatures: np.ndarray,
) -> dict[str, object]:
    state = initial_matrix.copy()
    age = np.zeros(NODE_COUNT, dtype=np.int64)
    innovation = np.sum(dynamics.process_variance, axis=0)
    fit_variance = innovation.copy()
    previous_temperature = initial_temperatures[-1].copy()
    earlier_temperature = initial_temperatures[-2].copy()
    mask = _off_diagonal()
    rows: list[tuple[float, ...]] = []
    for truth, selected in zip(
        trace.prr_receiver_by_transmitter, action.selected_columns, strict=True,
    ):
        age += 1
        error = np.asarray([
            np.mean((truth[:, node][mask[:, node]] - state[:, node][mask[:, node]]) ** 2)
            for node in range(NODE_COUNT)
        ])
        for node in range(NODE_COUNT):
            rows.append((
                error[node], age[node], innovation[node], innovation[node] * age[node],
                fit_variance[node], previous_temperature[node],
                previous_temperature[node] - earlier_temperature[node],
                trace.temperatures_c[len(rows) // NODE_COUNT, node],
            ))
        posterior = state.copy()
        for node in selected:
            delta = truth[:, node] - state[:, node]
            innovation[node] = 0.8 * innovation[node] + 0.2 * float(
                np.sum(delta[mask[:, node]] ** 2)
            )
            posterior[:, node] = truth[:, node]
            age[node] = 0
        state = posterior
        earlier_temperature = previous_temperature
        previous_temperature = trace.temperatures_c[len(rows) // NODE_COUNT - 1]
    array = np.asarray(rows)
    labels = (
        "age", "last_measured_innovation", "innovation_times_age", "fit_variance",
        "lagged_node_temperature", "lagged_node_temperature_delta",
        "same_evaluation_post_action_temperature",
    )
    return {
        "spearman_to_current_column_error": {
            label: _correlation(_rank(array[:, column]), _rank(array[:, 0]))
            for column, label in enumerate(labels, start=1)
        },
        "same_evaluation_temperature_is_evaluator_only": True,
    }


def _overlap(left: ActiveActionTrace, right: ActiveActionTrace) -> dict[str, float]:
    overlap = [
        len(set(a) & set(b)) / left.budget
        for a, b in zip(left.selected_columns, right.selected_columns, strict=True)
    ]
    jaccard = [
        len(set(a) & set(b)) / len(set(a) | set(b))
        for a, b in zip(left.selected_columns, right.selected_columns, strict=True)
    ]
    return {
        "mean_top_k_overlap": float(np.mean(overlap)),
        "mean_jaccard": float(np.mean(jaccard)),
        "exact_action_fraction": float(np.mean([
            a == b for a, b in zip(left.selected_columns, right.selected_columns, strict=True)
        ])),
    }


def run_active_monitoring_experiment(
    trace: ChirpBoxTrace, config: Mapping[str, object],
) -> dict[str, object]:
    factorial = config["root_cause_factorial"]
    fit = _phase(trace, "fit")
    evaluate = _phase(trace, "mechanism_select")
    budget = int(config["task"]["report_budget_k"])
    initial = fit.prr_receiver_by_transmitter[-1]
    age = fit_age_exponent(
        fit, budget=budget, train_fraction=float(factorial["fit_train_fraction"]),
        candidates=tuple(map(float, factorial["age_exponent_candidates"])),
    )
    spatial = fit_spatial_decoder(
        fit, budget=budget, train_fraction=float(factorial["fit_train_fraction"]),
        shrinkages=tuple(map(float, factorial["spatial_covariance_shrinkages"])),
    )
    selector_dynamics = fit_link_dynamics(fit, decoder="hold", budget=budget)
    actions: dict[str, ActiveActionTrace] = {}
    route = factorial["route_voi"]
    for selector in ACTION_SELECTORS:
        use_ar = selector in ("route_voi", "oracle_route")
        actions[selector] = build_action_trace(
            evaluate,
            spatial.dynamics if use_ar else selector_dynamics,
            selector=selector,
            initial_matrix=initial,
            selection_decoder="ar1" if use_ar else "hold",
            budget=budget,
            age_exponent=age.selected,
            route_samples=int(route["antithetic_samples"]),
            route_seed=int(route["public_seed"]),
        )
    runs: dict[tuple[str, str], FactorialMonitoringRun] = {}
    for selector, action in actions.items():
        for decoder in DECODERS:
            runs[(selector, decoder)] = decode_action_trace(
                evaluate, spatial.dynamics, action, decoder=decoder,
                initial_matrix=initial, spatial=spatial if decoder == "spatial_ar" else None,
                block_steps=int(factorial["chronological_block_steps"]),
            )
    legacy_mse = _best(runs, LEGACY_SELECTORS, "mse")
    legacy_route = _best(runs, LEGACY_SELECTORS, "route")
    candidate_mse = _best(runs, ("innovation_sqrt_age",), "mse")
    candidate_route = _best(runs, ("route_voi",), "route")
    oracle_mse = _best(runs, ("oracle_mse",), "mse")
    oracle_route = _best(runs, ("oracle_route",), "route")
    compare_arguments = {
        "block_steps": int(factorial["chronological_block_steps"]),
        "repeats": int(factorial["paired_block_bootstrap_replicates"]),
    }
    comparisons = {
        "mse_candidate_vs_legacy": _block_comparison(
            candidate_mse, legacy_mse, field="mse",
            seed=int(factorial["paired_block_bootstrap_seed"]), **compare_arguments,
        ),
        "mse_oracle_vs_legacy": _block_comparison(
            oracle_mse, legacy_mse, field="mse",
            seed=int(factorial["paired_block_bootstrap_seed"]) + 1, **compare_arguments,
        ),
        "route_candidate_vs_legacy": _block_comparison(
            candidate_route, legacy_route, field="route",
            seed=int(factorial["paired_block_bootstrap_seed"]) + 2, **compare_arguments,
        ),
        "route_oracle_vs_legacy": _block_comparison(
            oracle_route, legacy_route, field="route",
            seed=int(factorial["paired_block_bootstrap_seed"]) + 3, **compare_arguments,
        ),
    }
    minimum = float(factorial["minimum_opportunity_gain"])
    fraction = float(factorial["minimum_positive_blocks_fraction"])
    def passed(row: Mapping[str, object]) -> bool:
        return bool(
            row["relative_gain"] >= minimum
            and row["paired_block_bootstrap_95"][0] > 0
            and row["positive_blocks"] >= math.ceil(row["blocks"] * fraction)
        )
    legal_pass = passed(comparisons["mse_candidate_vs_legacy"]) or passed(
        comparisons["route_candidate_vs_legacy"]
    )
    opportunity_pass = passed(comparisons["mse_oracle_vs_legacy"]) or passed(
        comparisons["route_oracle_vs_legacy"]
    )
    return {
        "schema": "autorole.chirpbox-active-monitoring-result.v1",
        "task_id": config["task_id"],
        "source": {
            "file_sha256": trace.metadata["file_sha256"],
            "source_rows": trace.metadata["source_rows"],
            "fixed_stratum_rows": trace.metadata["fixed_stratum_rows"],
            "fit_steps": fit.steps,
            "mechanism_select_steps": evaluate.steps,
            "last_opened_local_time": evaluate.local_times[-1],
            "later_ranges_opened": False,
        },
        "calibration": {
            "age_exponent": {
                "train_steps": age.train_steps,
                "validation_steps": age.validation_steps,
                "candidates": age.candidates,
                "selected": age.selected,
                "validation_mse": age.validation_mse,
            },
            "spatial_decoder": {
                "shrinkage_candidates": spatial.candidates,
                "selected_shrinkage": spatial.shrinkage,
                "validation_mse": spatial.validation_mse,
                "covariance_sha256": _array_sha256(spatial.covariance),
            },
        },
        "actions": {
            name: {
                "sha256": action.action_sha256,
                "selection_decoder": action.selection_decoder,
                "admission_eligible": action.admission_eligible,
                "parameters": action.parameters,
            }
            for name, action in actions.items()
        },
        "rows": [_run_row(runs[(selector, decoder)], actions[selector])
                 for selector in ACTION_SELECTORS for decoder in DECODERS],
        "factorial_sha256": factorial_identity(tuple(runs.values())),
        "diagnostics": {
            "information": _information_audit(
                evaluate, selector_dynamics, actions["innovation_age"], initial,
                fit.temperatures_c[-2:],
            ),
            "sqrt_age_vs_mse_oracle_action_overlap": _overlap(
                actions["innovation_sqrt_age"], actions["oracle_mse"]
            ),
            "route_voi_vs_route_oracle_action_overlap": _overlap(
                actions["route_voi"], actions["oracle_route"]
            ),
        },
        "comparisons": comparisons,
        "decision": {
            "legal_mechanism_passed": legal_pass,
            "action_space_opportunity_passed": opportunity_pass,
            "open_development_replication": legal_pass,
            "status": (
                "OPEN_DEVELOPMENT_REPLICATION" if legal_pass else
                "CONTINUE_CAUSAL_MECHANISM_REWORK" if opportunity_pass else
                "REJECT_CHIRPBOX_ACTIVE_MONITORING_TASK"
            ),
        },
        "boundaries": {
            "each_action_trace_shared_exactly_across_decoders": True,
            "fit_only_hyperparameter_selection": True,
            "mechanism_select_only_scoring": True,
            "oracle_actions_admission_ineligible": True,
            "aggregate_prr_not_individual_packet_outcomes": True,
            "no_later_range_learner_firmware_hardware_or_ui": True,
        },
    }


__all__ = ["ACTION_SELECTORS", "DECODERS", "load_experiment_config", "run_active_monitoring_experiment"]
