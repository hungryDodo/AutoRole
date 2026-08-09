"""Frozen validation-only KAIST persistent target-dropout feasibility gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.kaist_dropout_model import (
    bidder_feature,
    decoder_feature,
    fit_q7_bid_calibration,
    fit_ridge,
    fixed_target_history,
    local_feature,
    macro_rmse,
    predict_ridge,
    quantize_bid_q7,
    reporter_pairs,
)
from autorole.train.kaist_dropout_source import validate_kaist_dropout_source


PASS_ACTION = "allow_one_kaist_ctde_seed_after_q7_bidder_parity"
FAIL_ACTION = "stop_kaist_dynamic_role_without_k_burst_history_threshold_or_seed_tuning"


@dataclass(frozen=True)
class KaistDropoutConfig:
    history_steps: int = 16
    burst_steps: int = 32
    burst_starts: tuple[int, ...] = (32, 176, 320, 464)
    reporter_count: int = 2
    crossfit_folds: int = 5
    decoder_ridge: float = 0.001
    local_ridge: float = 0.001
    bidder_ridge: float = 0.001
    shuffle_offset: int = 97
    static_gain_min: float = 0.05
    local_bid_gain_min: float = 0.05
    source_file_wins_min: int = 10
    expected_source_files: int = 15
    pair_difference_min: float = 0.20
    shuffle_retained_gain_max: float = 0.50

    def validate(self, *, nodes: int, channels: int, steps_per_group: int) -> None:
        if self != type(self)():
            raise ValueError("KAIST dropout config must match the frozen v1 contract")
        if nodes != 4 or channels != 8 or self.reporter_count != 2:
            raise ValueError("KAIST dropout gate requires four nodes, eight channels, and K=2")
        if (
            self.history_steps != 16
            or self.burst_steps != 32
            or self.burst_starts != (32, 176, 320, 464)
            or self.crossfit_folds != 5
            or steps_per_group != 600
        ):
            raise ValueError("KAIST dropout task geometry drifted")
        if any(
            start < self.history_steps or start + self.burst_steps > steps_per_group
            for start in self.burst_starts
        ):
            raise ValueError("KAIST dropout burst crosses a source-file boundary")


def _source_groups(
    data: SensorGraphData, split_name: str, *, expected_groups: int, steps_per_group: int
) -> list[tuple[str, np.ndarray]]:
    if split_name not in {"train", "val"}:
        raise ValueError("KAIST gate may only open train or validation groups")
    if data.split is None:
        raise ValueError("KAIST source is missing its split")
    groups = np.asarray(data.metadata.get("groups_by_time", []), dtype=object)
    if groups.shape != (data.x.shape[0],):
        raise ValueError("KAIST source group vector is invalid")
    allowed = np.asarray(getattr(data.split, split_name), dtype=np.int64)
    allowed_set = set(int(value) for value in allowed)
    result = []
    for name in sorted(set(str(groups[index]) for index in allowed)):
        indices = np.flatnonzero(groups == name).astype(np.int64)
        if any(int(index) not in allowed_set for index in indices):
            raise ValueError("KAIST source file crosses a split")
        if len(indices) != steps_per_group or np.any(np.diff(indices) != 1):
            raise ValueError("KAIST source file is not a contiguous 600-step group")
        result.append((name, indices))
    if len(result) != expected_groups:
        raise ValueError(f"KAIST gate requires exactly {expected_groups} source files")
    return result


def _burst_target(file_rank: int, burst_rank: int) -> int:
    return (int(file_rank) + int(burst_rank)) % 4


def _decoder_rows(
    data: SensorGraphData,
    groups: list[tuple[str, np.ndarray]],
    config: KaistDropoutConfig,
    *,
    file_ranks: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    decoder_x, decoder_y, local_x, local_y = [], [], [], []
    for local_rank, (file_name, group) in enumerate(groups):
        file_rank = (
            local_rank if file_ranks is None else int(file_ranks[file_name])
        )
        for burst_rank, start in enumerate(config.burst_starts):
            target_node = _burst_target(file_rank, burst_rank)
            history = fixed_target_history(
                data.x, group, start, target_node, config.history_steps
            )
            for age in range(config.burst_steps):
                offset = start + age
                truth = np.asarray(data.x[group[offset], target_node], dtype=np.float64)
                local_x.append(
                    local_feature(history, target_node, 4, age, config.burst_steps)
                )
                local_y.append(truth)
                for pair in reporter_pairs(target_node):
                    decoder_x.append(
                        decoder_feature(
                            data.x,
                            group,
                            history,
                            offset,
                            target_node,
                            pair,
                            age,
                            config.burst_steps,
                        )
                    )
                    decoder_y.append(truth)
    return tuple(np.asarray(rows, dtype=np.float64) for rows in (decoder_x, decoder_y, local_x, local_y))


def _crossfit_selection(
    data: SensorGraphData,
    train_groups: list[tuple[str, np.ndarray]],
    config: KaistDropoutConfig,
) -> tuple[dict[int, tuple[int, int]], np.ndarray, np.ndarray]:
    bidder_x, bidder_y = [], []
    pair_sse = {
        (target, pair): np.zeros(data.x.shape[2], dtype=np.float64)
        for target in range(4)
        for pair in reporter_pairs(target)
    }
    pair_count = {(target, pair): 0 for target, pair in pair_sse}
    file_ranks = {name: rank for rank, (name, _) in enumerate(train_groups)}
    for fold in range(config.crossfit_folds):
        fit_groups = [row for rank, row in enumerate(train_groups) if rank % 5 != fold]
        held_groups = [
            (rank, row) for rank, row in enumerate(train_groups) if rank % 5 == fold
        ]
        decoder_x, decoder_y, _, _ = _decoder_rows(
            data, fit_groups, config, file_ranks=file_ranks
        )
        decoder = fit_ridge(decoder_x, decoder_y, config.decoder_ridge)
        for file_rank, (_, group) in held_groups:
            for burst_rank, start in enumerate(config.burst_starts):
                target_node = _burst_target(file_rank, burst_rank)
                history = fixed_target_history(
                    data.x, group, start, target_node, config.history_steps
                )
                candidates = [node for node in range(4) if node != target_node]
                for age in range(config.burst_steps):
                    offset = start + age
                    truth = np.asarray(data.x[group[offset], target_node], dtype=np.float64)
                    errors = {}
                    for pair in reporter_pairs(target_node):
                        feature = decoder_feature(
                            data.x,
                            group,
                            history,
                            offset,
                            target_node,
                            pair,
                            age,
                            config.burst_steps,
                        )
                        prediction = predict_ridge(feature, decoder)[0]
                        squared = np.square(prediction - truth)
                        errors[pair] = float(np.mean(squared))
                        pair_sse[(target_node, pair)] += squared
                        pair_count[(target_node, pair)] += 1
                    for reporter in candidates:
                        excluded_pair = tuple(node for node in candidates if node != reporter)
                        bidder_x.append(
                            bidder_feature(
                                data.x,
                                group,
                                offset,
                                reporter,
                                target_node,
                                config.history_steps,
                                age,
                                config.burst_steps,
                            )
                        )
                        bidder_y.append(np.log1p(errors[excluded_pair]))
    static = {}
    for target in range(4):
        scored = []
        for pair in reporter_pairs(target):
            rmse = np.sqrt(pair_sse[(target, pair)] / pair_count[(target, pair)])
            scored.append((float(np.mean(rmse)), pair))
        static[target] = min(scored)[1]
    return static, np.asarray(bidder_x, dtype=np.float64), np.asarray(bidder_y)


def _select_bid_pair(
    data: SensorGraphData,
    group: np.ndarray,
    offset: int,
    target: int,
    age: int,
    config: KaistDropoutConfig,
    bidder: np.ndarray,
    calibration: dict[str, float],
    *,
    shift: int = 0,
) -> tuple[int, int]:
    candidates = [node for node in range(4) if node != target]
    features = np.stack(
        [
            bidder_feature(
                data.x,
                group,
                offset,
                node,
                target,
                config.history_steps,
                age,
                config.burst_steps,
                circular_shift=shift,
            )
            for node in candidates
        ]
    )
    bids = quantize_bid_q7(predict_ridge(features, bidder), calibration)
    ranked = sorted(zip(candidates, bids.tolist()), key=lambda row: (-row[1], row[0]))
    return tuple(sorted(node for node, _ in ranked[:2]))


def describe_kaist_dropout_gate(data: SensorGraphData, config: KaistDropoutConfig) -> dict:
    validate_kaist_dropout_source(data, config)
    train = _source_groups(
        data, "train", expected_groups=config.expected_source_files, steps_per_group=600
    )
    validation = _source_groups(
        data, "val", expected_groups=config.expected_source_files, steps_per_group=600
    )
    return {
        "train_source_files": len(train),
        "validation_source_files": len(validation),
        "bursts_per_file": len(config.burst_starts),
        "validation_bursts": len(validation) * len(config.burst_starts),
        "validation_target_steps": len(validation)
        * len(config.burst_starts)
        * config.burst_steps,
        "held_out_test_consulted": False,
    }


def run_kaist_dropout_gate(data: SensorGraphData, config: KaistDropoutConfig) -> dict:
    description = describe_kaist_dropout_gate(data, config)
    train_groups = _source_groups(
        data, "train", expected_groups=config.expected_source_files, steps_per_group=600
    )
    val_groups = _source_groups(
        data, "val", expected_groups=config.expected_source_files, steps_per_group=600
    )
    static_pairs, bidder_x, bidder_y = _crossfit_selection(data, train_groups, config)
    all_decoder_x, all_decoder_y, all_local_x, all_local_y = _decoder_rows(
        data, train_groups, config
    )
    decoder = fit_ridge(all_decoder_x, all_decoder_y, config.decoder_ridge)
    local = fit_ridge(all_local_x, all_local_y, config.local_ridge)
    bidder = fit_ridge(bidder_x, bidder_y, config.bidder_ridge)
    calibration = fit_q7_bid_calibration(predict_ridge(bidder_x, bidder))

    targets = []
    predictions = {
        name: []
        for name in (
            "local_fixed_history",
            "train_static_k2",
            "local_bid_k2",
            "noncausal_state_shuffle_control_k2",
            "target_aware_step_mse_oracle_k2",
        )
    }
    schedules = {name: [] for name in ("train_static_k2", "local_bid_k2", "noncausal_state_shuffle_control_k2", "target_aware_step_mse_oracle_k2")}
    pair_counts = {
        name: {str(target): {str(pair): 0 for pair in reporter_pairs(target)} for target in range(4)}
        for name in schedules
    }
    file_names, ages = [], []
    pair_differences = 0
    for file_rank, (file_name, group) in enumerate(val_groups):
        for burst_rank, start in enumerate(config.burst_starts):
            target_node = _burst_target(file_rank, burst_rank)
            history = fixed_target_history(
                data.x, group, start, target_node, config.history_steps
            )
            for age in range(config.burst_steps):
                offset = start + age
                truth = np.asarray(data.x[group[offset], target_node], dtype=np.float64)
                targets.append(truth)
                file_names.append(file_name)
                ages.append(age)
                predictions["local_fixed_history"].append(
                    predict_ridge(
                        local_feature(history, target_node, 4, age, config.burst_steps),
                        local,
                    )[0]
                )
                static_pair = static_pairs[target_node]
                local_bid_pair = _select_bid_pair(
                    data, group, offset, target_node, age, config, bidder, calibration
                )
                shuffle_pair = _select_bid_pair(
                    data,
                    group,
                    offset,
                    target_node,
                    age,
                    config,
                    bidder,
                    calibration,
                    shift=config.shuffle_offset,
                )
                pair_differences += int(local_bid_pair != static_pair)
                pair_predictions = {}
                for pair in reporter_pairs(target_node):
                    feature = decoder_feature(
                        data.x,
                        group,
                        history,
                        offset,
                        target_node,
                        pair,
                        age,
                        config.burst_steps,
                    )
                    pair_predictions[pair] = predict_ridge(feature, decoder)[0]
                predictions["train_static_k2"].append(pair_predictions[static_pair])
                predictions["local_bid_k2"].append(pair_predictions[local_bid_pair])
                predictions["noncausal_state_shuffle_control_k2"].append(pair_predictions[shuffle_pair])
                oracle_pair = min(
                    reporter_pairs(target_node),
                    key=lambda pair: (float(np.mean(np.square(pair_predictions[pair] - truth))), pair),
                )
                predictions["target_aware_step_mse_oracle_k2"].append(pair_predictions[oracle_pair])
                chosen = {
                    "train_static_k2": static_pair,
                    "local_bid_k2": local_bid_pair,
                    "noncausal_state_shuffle_control_k2": shuffle_pair,
                    "target_aware_step_mse_oracle_k2": oracle_pair,
                }
                for arm, pair in chosen.items():
                    schedules[arm].append((file_name, burst_rank, age, target_node, *pair))
                    pair_counts[arm][str(target_node)][str(pair)] += 1

    target_array = np.asarray(targets)
    prediction_arrays = {name: np.asarray(values) for name, values in predictions.items()}
    metrics = {name: macro_rmse(target_array, values) for name, values in prediction_arrays.items()}
    age_array = np.asarray(ages)
    phase_metrics = {
        phase: {
            name: macro_rmse(target_array[selected], values[selected])
            for name, values in prediction_arrays.items()
        }
        for phase, selected in {
            "onset": age_array < 4,
            "interior": age_array >= 4,
        }.items()
    }
    file_array = np.asarray(file_names, dtype=object)
    file_rows = []
    for name in sorted(set(file_names)):
        selected = file_array == name
        static_metric = macro_rmse(target_array[selected], prediction_arrays["train_static_k2"][selected])
        dynamic_metric = macro_rmse(target_array[selected], prediction_arrays["local_bid_k2"][selected])
        file_rows.append(
            {
                "source_file": name,
                "static_macro_rmse": static_metric["macro_rmse"],
                "local_bid_macro_rmse": dynamic_metric["macro_rmse"],
                "local_bid_wins": dynamic_metric["macro_rmse"] < static_metric["macro_rmse"],
            }
        )

    local_value = float(metrics["local_fixed_history"]["macro_rmse"])
    static_value = float(metrics["train_static_k2"]["macro_rmse"])
    dynamic_value = float(metrics["local_bid_k2"]["macro_rmse"])
    shuffle_value = float(metrics["noncausal_state_shuffle_control_k2"]["macro_rmse"])
    static_gain = (local_value - static_value) / local_value
    dynamic_gain = (static_value - dynamic_value) / static_value
    shuffle_gain = (static_value - shuffle_value) / static_value
    file_wins = sum(bool(row["local_bid_wins"]) for row in file_rows)
    pair_difference_fraction = pair_differences / len(target_array)
    onset_ok = (
        phase_metrics["onset"]["local_bid_k2"]["macro_rmse"]
        <= phase_metrics["onset"]["train_static_k2"]["macro_rmse"]
    )
    interior_ok = (
        phase_metrics["interior"]["local_bid_k2"]["macro_rmse"]
        <= phase_metrics["interior"]["train_static_k2"]["macro_rmse"]
    )
    checks = {
        "static_gain": static_gain >= config.static_gain_min,
        "local_bid_gain": dynamic_gain >= config.local_bid_gain_min,
        "source_file_wins": file_wins >= config.source_file_wins_min,
        "onset_not_worse": onset_ok,
        "interior_not_worse": interior_ok,
        "pair_difference": pair_difference_fraction >= config.pair_difference_min,
        "state_shuffle_attribution": shuffle_gain
        <= config.shuffle_retained_gain_max * dynamic_gain,
    }
    passed = all(checks.values())
    return {
        "schema": "autorole.kaist-persistent-dropout-result.unbound.v1",
        "evidence_scope": "in_memory_unbound",
        "config": asdict(config),
        "description": description,
        "metrics": metrics,
        "phase_metrics": phase_metrics,
        "source_files": file_rows,
        "selection": {
            "static_pairs_by_target": {
                str(target): list(pair) for target, pair in static_pairs.items()
            },
            "local_bid_source_file_wins": int(file_wins),
            "pair_differences_from_static": int(pair_differences),
            "pair_comparisons": int(len(target_array)),
            "pair_difference_fraction": float(pair_difference_fraction),
            "bid_calibration": calibration,
            "schedule_sha256": {
                name: canonical_sha256(rows) for name, rows in schedules.items()
            },
            "pair_counts_by_target": pair_counts,
        },
        "relative_gains": {
            "static_over_local": float(static_gain),
            "local_bid_over_static": float(dynamic_gain),
            "state_shuffle_over_static": float(shuffle_gain),
        },
        "budget": {
            "bidder_forwards_per_step": 3,
            "q7_bid_scalars_per_step": 3,
            "reporter_payload_feature_scalars_per_step": 16,
            "reporter_payload_encoding": "train_normalized_float_gate_only",
            "decoder_forwards_per_step": 1,
            "target_request_control_fields_per_burst": 2,
            "equal_budget_scope": "logical_forward_scalar_and_common_control_counts",
            "static_and_dynamic_logical_budget_equal": True,
        },
        "scientific_flags": {
            "persistent_target_dropout": True,
            "whole_node_or_radio_failure": False,
            "target_remains_alive_and_announces_request": True,
            "local_bidder_uses_allowed_runtime_inputs": True,
            "q7_bid_output_simulated": True,
            "integer_bidder_kernel_parity": False,
            "reporter_payload_encoding": "train_normalized_float_gate_only",
            "state_shuffle_control_noncausal": True,
            "state_shuffle_control_deployable": False,
            "oracle_uses_validation_target": True,
            "oracle_deployable": False,
            "registered_physical_geometry": False,
            "held_out_test_consulted": False,
        },
        "gate_checks": checks,
        "passed": passed,
        "unbound_outcome": "pass" if passed else "fail",
    }


__all__ = [
    "FAIL_ACTION",
    "KaistDropoutConfig",
    "PASS_ACTION",
    "describe_kaist_dropout_gate",
    "run_kaist_dropout_gate",
    "validate_kaist_dropout_source",
]
