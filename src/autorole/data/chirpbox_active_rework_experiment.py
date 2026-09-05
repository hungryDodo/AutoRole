"""Experiment composition for bounded ChirpBox active-monitoring rework."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal, Mapping

import numpy as np

from autorole.data.chirpbox import ChirpBoxTrace, load_chirpbox_task
from autorole.data.chirpbox_active_factorial import (
    _decode_arrays,
    _slice,
    build_action_trace,
    fit_age_exponent,
)
from autorole.data.chirpbox_active_monitoring import fit_link_dynamics
from autorole.data.chirpbox_active_rework import (
    ReworkSeries,
    _analog_rollout,
    _decode_low_rank,
    _series_from_arrays,
    build_route_coverage_trace,
    fit_low_rank_decoder,
    fit_sequential_analog,
)


def load_rework_config(path: str | Path) -> dict[str, object]:
    value = load_chirpbox_task(Path(path))
    row = value.get("bounded_rework", {})
    if any((
        row.get("output_json") != "outputs/p1r_chirpbox/chirpbox_bounded_rework_v2.json",
        float(row.get("fit_train_fraction", -1)) != 0.7,
        tuple(row.get("low_rank", {}).get("ranks", ())) != (2, 4, 8, 16, 32, 64),
        tuple(row.get("low_rank", {}).get("observation_noise_multipliers", ()))
        != (0.5, 1.0, 2.0, 4.0),
        tuple(row.get("route_coverage", {}).get("reserved_oldest_columns", ()))
        != (0, 1, 2, 3, 4),
        row.get("route_coverage", {}).get("antithetic_samples") != 32,
        row.get("route_coverage", {}).get("public_seed") != 2_026_090_501,
        tuple(row.get("sequential_analog", {}).get("prior_neighbor_candidates", ()))
        != (8, 16, 32, 64, 128),
        tuple(row.get("sequential_analog", {}).get("posterior_neighbor_candidates", ()))
        != (1, 3, 5, 8, 16),
        row.get("sequential_analog", {}).get("protocol_accounting_complete") is not False,
        row.get("chronological_block_steps") != 24,
        row.get("paired_block_bootstrap_replicates") != 4000,
        row.get("paired_block_bootstrap_seed") != 2_026_090_503,
        float(row.get("minimum_gain", -1)) != 0.15,
        float(row.get("minimum_positive_blocks_fraction", -1)) != 0.8,
    )):
        raise ValueError("ChirpBox bounded-rework contract changed")
    return value


def _phase(trace: ChirpBoxTrace, phase: str) -> ChirpBoxTrace:
    keep = np.asarray([item == phase for item in trace.phases])
    if not np.any(keep):
        raise ValueError(f"missing ChirpBox phase: {phase}")
    return ChirpBoxTrace(
        timestamps_utc=trace.timestamps_utc[keep],
        local_times=tuple(np.asarray(trace.local_times)[keep]),
        phases=tuple(np.asarray(trace.phases)[keep]),
        temperatures_c=trace.temperatures_c[keep],
        prr_receiver_by_transmitter=trace.prr_receiver_by_transmitter[keep],
        metadata=trace.metadata,
    )


def _comparison(
    candidate: ReworkSeries,
    reference: ReworkSeries,
    *,
    field: Literal["mse", "route_regret"],
    block_steps: int,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    left = getattr(candidate, field)
    right = getattr(reference, field)
    slices = tuple(slice(start, min(start + block_steps, len(left)))
                   for start in range(0, len(left), block_steps))
    left_sum = np.asarray([np.sum(left[item]) for item in slices])
    right_sum = np.asarray([np.sum(right[item]) for item in slices])
    block_gain = 1.0 - left_sum / right_sum
    generator = np.random.default_rng(seed)
    sampled = generator.integers(0, len(slices), size=(repeats, len(slices)))
    bootstrap = 1.0 - np.sum(left_sum[sampled], axis=1) / np.sum(right_sum[sampled], axis=1)
    return {
        "candidate": candidate.label,
        "reference": reference.label,
        "field": field,
        "candidate_mean": float(np.mean(left)),
        "reference_mean": float(np.mean(right)),
        "relative_gain": float(1.0 - np.sum(left) / np.sum(right)),
        "positive_blocks": int(np.sum(block_gain > 0)),
        "blocks": len(slices),
        "block_relative_gains": block_gain.tolist(),
        "paired_block_bootstrap_95": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
    }


def _row(series: ReworkSeries, budget: int) -> dict[str, object]:
    return {
        "label": series.label,
        "action_sha256": series.action_sha256,
        "admission_eligible": series.admission_eligible,
        "summary": {
            "steps": len(series.mse),
            "full_directed_prr_mse": float(np.mean(series.mse)),
            "full_directed_prr_rmse": float(np.sqrt(np.mean(series.mse))),
            "connectivity_f1": float(np.mean(series.connectivity_f1)),
            "route_reliability_regret": float(np.mean(series.route_regret)),
            "selected_probe_columns": len(series.mse) * budget,
            "probe_packet_transmissions": len(series.mse) * budget * 20,
            "receiver_windows": len(series.mse) * budget * 20 * 20,
        },
    }


def run_bounded_rework_experiment(
    trace: ChirpBoxTrace, config: Mapping[str, object],
) -> dict[str, object]:
    row = config["bounded_rework"]
    fit = _phase(trace, "fit")
    evaluate = _phase(trace, "mechanism_select")
    budget = int(config["task"]["report_budget_k"])
    initial = fit.prr_receiver_by_transmitter[-1]
    low = row["low_rank"]
    low_rank = fit_low_rank_decoder(
        fit, budget=budget, train_fraction=float(row["fit_train_fraction"]),
        ranks=tuple(map(int, low["ranks"])),
        noise_multipliers=tuple(map(float, low["observation_noise_multipliers"])),
    )
    age = fit_age_exponent(
        fit, budget=budget, train_fraction=float(row["fit_train_fraction"]),
        candidates=(0.0, 0.5, 1.0),
    )
    hold_dynamics = fit_link_dynamics(fit, decoder="hold", budget=budget)
    actions = {
        "cyclic": build_action_trace(
            evaluate, low_rank.dynamics, selector="cyclic", initial_matrix=initial, budget=budget,
        ),
        "innovation_sqrt_age": build_action_trace(
            evaluate, hold_dynamics, selector="innovation_sqrt_age", initial_matrix=initial,
            budget=budget, age_exponent=age.selected,
        ),
    }
    series: dict[str, ReworkSeries] = {}
    for name, action in actions.items():
        series[f"{name}_ar1"] = _series_from_arrays(
            f"{name}_ar1", action,
            _decode_arrays(
                evaluate, low_rank.dynamics, action.selected_columns,
                decoder="ar1", initial_matrix=initial,
            ),
        )
        series[f"{name}_low_rank"] = _series_from_arrays(
            f"{name}_low_rank", action,
            _decode_low_rank(
                evaluate, low_rank.dynamics, action.selected_columns, initial,
                low_rank.basis, low_rank.specific_variance,
                low_rank.observation_noise_multiplier,
            ),
        )

    split = int(np.floor(fit.steps * float(row["fit_train_fraction"])))
    train = _slice(fit, 0, split, "fit")
    validation = _slice(fit, split, fit.steps, "mechanism_select")
    route_cfg = row["route_coverage"]
    route_train_dynamics = fit_link_dynamics(train, decoder="ar1", budget=budget)
    coverage_validation: dict[str, float] = {}
    for reserved in map(int, route_cfg["reserved_oldest_columns"]):
        action = build_route_coverage_trace(
            validation, route_train_dynamics,
            initial_matrix=train.prr_receiver_by_transmitter[-1], reserved_oldest=reserved,
            budget=budget, samples=int(route_cfg["antithetic_samples"]),
            seed=int(route_cfg["public_seed"]),
        )
        _, _, route = _decode_arrays(
            validation, route_train_dynamics, action.selected_columns,
            decoder="ar1", initial_matrix=train.prr_receiver_by_transmitter[-1],
        )
        coverage_validation[str(reserved)] = float(np.mean(route))
    selected_coverage = min(
        map(int, route_cfg["reserved_oldest_columns"]),
        key=lambda value: (coverage_validation[str(value)], value),
    )
    coverage_series: dict[int, ReworkSeries] = {}
    for reserved in map(int, route_cfg["reserved_oldest_columns"]):
        action = build_route_coverage_trace(
            evaluate, low_rank.dynamics, initial_matrix=initial,
            reserved_oldest=reserved, budget=budget,
            samples=int(route_cfg["antithetic_samples"]), seed=int(route_cfg["public_seed"]),
        )
        coverage_series[reserved] = _series_from_arrays(
            f"route_coverage_{reserved}_ar1", action,
            _decode_arrays(
                evaluate, low_rank.dynamics, action.selected_columns,
                decoder="ar1", initial_matrix=initial,
            ),
            admission_eligible=reserved == selected_coverage,
        )
        series[f"route_coverage_{reserved}_ar1"] = coverage_series[reserved]

    analog_cfg = row["sequential_analog"]
    analog = fit_sequential_analog(
        fit, budget=budget, train_fraction=float(row["fit_train_fraction"]),
        prior_candidates=tuple(map(int, analog_cfg["prior_neighbor_candidates"])),
        posterior_candidates=tuple(map(int, analog_cfg["posterior_neighbor_candidates"])),
    )
    for mode in ("combined", "decoder_only_cyclic", "action_only_ar"):
        result = _analog_rollout(
            evaluate, fit, initial_matrix=initial,
            prior_neighbors=analog.prior_neighbors, posterior_neighbors=analog.posterior_neighbors,
            mode=mode, budget=budget,
        )
        series[result.label] = result

    compare_args = {
        "block_steps": int(row["chronological_block_steps"]),
        "repeats": int(row["paired_block_bootstrap_replicates"]),
    }
    cyclic = series["cyclic_ar1"]
    comparisons = {
        "low_rank_cyclic_mse": _comparison(
            series["cyclic_low_rank"], cyclic, field="mse",
            seed=int(row["paired_block_bootstrap_seed"]), **compare_args,
        ),
        "low_rank_innovation_mse": _comparison(
            series["innovation_sqrt_age_low_rank"], series["innovation_sqrt_age_ar1"],
            field="mse", seed=int(row["paired_block_bootstrap_seed"]) + 1, **compare_args,
        ),
        "fit_selected_coverage_route": _comparison(
            coverage_series[selected_coverage], cyclic, field="route_regret",
            seed=int(row["paired_block_bootstrap_seed"]) + 2, **compare_args,
        ),
        "posthoc_best_coverage_route": _comparison(
            min(coverage_series.values(), key=lambda item: float(np.mean(item.route_regret))),
            cyclic, field="route_regret",
            seed=int(row["paired_block_bootstrap_seed"]) + 3, **compare_args,
        ),
        "sequential_combined_mse": _comparison(
            series["sequential_analog_combined"], cyclic, field="mse",
            seed=int(row["paired_block_bootstrap_seed"]) + 4, **compare_args,
        ),
        "sequential_action_only_mse": _comparison(
            series["sequential_analog_action_only_ar"], cyclic, field="mse",
            seed=int(row["paired_block_bootstrap_seed"]) + 5, **compare_args,
        ),
        "sequential_decoder_only_mse": _comparison(
            series["sequential_analog_decoder_only_cyclic"], cyclic, field="mse",
            seed=int(row["paired_block_bootstrap_seed"]) + 6, **compare_args,
        ),
    }
    minimum = float(row["minimum_gain"])
    positive = math.ceil(
        comparisons["low_rank_cyclic_mse"]["blocks"]
        * float(row["minimum_positive_blocks_fraction"])
    )

    def passed(value: Mapping[str, object]) -> bool:
        return bool(
            value["relative_gain"] >= minimum
            and value["positive_blocks"] >= positive
            and value["paired_block_bootstrap_95"][0] > 0
        )

    legal_pass = any(passed(comparisons[key]) for key in (
        "low_rank_cyclic_mse", "low_rank_innovation_mse", "fit_selected_coverage_route",
    ))
    sequential_pass = passed(comparisons["sequential_combined_mse"])
    result_rows = [_row(item, budget) for item in series.values()]
    identity = hashlib.sha256(json.dumps(
        result_rows, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    return {
        "schema": "autorole.chirpbox-active-rework-result.v2",
        "task_id": config["task_id"],
        "source": {
            "file_sha256": trace.metadata["file_sha256"],
            "fit_steps": fit.steps,
            "mechanism_select_steps": evaluate.steps,
            "last_opened_local_time": evaluate.local_times[-1],
            "later_ranges_opened": False,
        },
        "calibration": {
            "low_rank": {
                "selected_rank": low_rank.rank,
                "selected_observation_noise_multiplier": low_rank.observation_noise_multiplier,
                "validation_mse": low_rank.validation_mse,
            },
            "route_coverage": {
                "selected_reserved_oldest": selected_coverage,
                "validation_route_regret": coverage_validation,
            },
            "sequential_analog": {
                "selected_prior_neighbors": analog.prior_neighbors,
                "selected_posterior_neighbors": analog.posterior_neighbors,
                "validation_mse": analog.validation_mse,
            },
        },
        "rows": result_rows,
        "factorial_sha256": identity,
        "comparisons": comparisons,
        "decision": {
            "legal_mechanism_passed": legal_pass,
            "sequential_task_opportunity_passed": sequential_pass,
            "open_later_ranges": False,
            "status": (
                "OPEN_DEVELOPMENT_REPLICATION" if legal_pass else
                "DESIGN_AND_ACCOUNT_SEQUENTIAL_PROTOCOL" if sequential_pass else
                "CLOSE_CHIRPBOX_K4_CURRENT_MATRIX_REWORK_AND_PIVOT"
            ),
        },
        "boundaries": {
            "all_hyperparameters_fit_only": True,
            "fixed_actions_shared_across_ar1_and_low_rank_decoders": True,
            "route_coverage_current_matrix_blind": True,
            "posthoc_coverage_rows_admission_ineligible": True,
            "sequential_analog_uses_only_already_measured_current_columns": True,
            "sequential_protocol_feedback_and_control_not_accounted": True,
            "no_later_range_learner_firmware_hardware_or_ui": True,
        },
    }


__all__ = ["load_rework_config", "run_bounded_rework_experiment"]
