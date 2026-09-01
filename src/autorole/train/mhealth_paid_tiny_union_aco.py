"""Paid tiny-logit union reference for sequential rich-compute acquisition."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from autorole.data.mhealth import ARCHIVE_SHA256, NODE_IDS, SEALED_SUBJECTS, SUBJECTS, load_mhealth_dataset
from autorole.data.types import SensorGraphData
from autorole.train.compute_acquisition_models import true_action_utilities
from autorole.train.mhealth_compute_acquisition import (
    EXECUTABLE_ARMS,
    action_metric,
    balanced_error,
    base_outputs,
    oracle_actions,
    schedule_sha256,
    shift_within_segments,
    subject_macro_fixed_error,
    validate_pilot_config,
    window_phase,
)
from autorole.train.mhealth_compute_windows import (
    ACTIVITY_IDS,
    NODE_COUNT,
    MHealthComputeWindows,
    build_mhealth_compute_windows,
    mhealth_activity_labels,
)


BASE_RECIPE_PATH = "configs/tasks/mhealth_compute_acquisition_pilot.yaml"
BASE_RECIPE_SHA256 = "15e8ccc9958b29674d2259fe29b05b6ce75f6dca7f5353a2f6cf4382a6693321"


def _exact_keys(value: object, expected: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{name} keys changed")
    return value


def validate_aco_config(config: Mapping[str, Any]) -> dict[str, Any]:
    root = _exact_keys(
        config,
        {"schema", "task_id", "base_recipe", "method", "controls", "gate", "decision"},
        "ACO config",
    )
    if (
        root["schema"] != "autorole.mhealth_paid_tiny_union_aco_pilot.v1"
        or root["task_id"] != "mhealth-paid-tiny-union-aco-pilot-v1"
        or root["base_recipe"]
        != {"path": BASE_RECIPE_PATH, "sha256": BASE_RECIPE_SHA256}
    ):
        raise ValueError("ACO identity or base recipe changed")
    method = _exact_keys(
        root["method"],
        {
            "type", "fit", "neighbors", "distance", "weights", "input",
            "forbidden_input", "target", "action",
        },
        "ACO method",
    )
    if method != {
        "type": "approximate_acquisition_conditioned_oracle_knn",
        "fit": "nested_inner_leave_one_subject_out",
        "neighbors": 64,
        "distance": "standardized_squared_euclidean",
        "weights": "uniform",
        "input": ["all_paid_tiny_log_probabilities", "public_window_phase"],
        "forbidden_input": [
            "current_activity_label", "raw_peer_moments", "current_rich_output",
            "future_values", "held_subject_fit_rows", "sealed_subjects",
        ],
        "target": "expected_negative_counterfactual_fused_cross_entropy",
        "action": "exact_k1_rich_node_after_tiny_logit_delivery",
    }:
        raise ValueError("ACO method or information boundary changed")
    controls = _exact_keys(root["controls"], {"executable", "diagnostic", "alignment"}, "controls")
    if controls != {
        "executable": list(EXECUTABLE_ARMS),
        "diagnostic": [
            "all_tiny", "all_rich", "held_subject_best_fixed_k1",
            "same_window_label_oracle_k1",
        ],
        "alignment": "within_segment_nonzero_action_shift",
    }:
        raise ValueError("ACO control roster changed")
    gate = _exact_keys(
        root["gate"],
        {
            "minimum_relative_gain", "minimum_subject_wins", "total_subjects",
            "minimum_oracle_headroom_recovery", "minimum_action_change_fraction",
            "minimum_shift_removed_gain_fraction",
        },
        "ACO gate",
    )
    if gate != {
        "minimum_relative_gain": 0.05,
        "minimum_subject_wins": 5,
        "total_subjects": 6,
        "minimum_oracle_headroom_recovery": 0.20,
        "minimum_action_change_fraction": 0.02,
        "minimum_shift_removed_gain_fraction": 0.50,
    }:
        raise ValueError("ACO gates changed")
    decision = _exact_keys(root["decision"], {"pass", "fail", "scope"}, "decision")
    if decision != {
        "pass": "OPEN_PAID_TINY_UNION_COMPUTE_ROUTE_FOR_PAMAP2_REPLICATION_AND_LATENCY_ACCOUNTING",
        "fail": "REJECT_PAID_TINY_UNION_ACO_V1",
        "scope": "train_only_exploratory_causal_task_headroom_extra_request_latency_not_yet_admitted",
    }:
        raise ValueError("ACO decision boundary changed")
    return dict(root)


@dataclass(frozen=True)
class FittedConditionalKNN:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    normalized_features: np.ndarray
    utilities: np.ndarray
    neighbors: int


def paid_tiny_union_features(tiny_logp: np.ndarray, phase: np.ndarray) -> np.ndarray:
    values = np.asarray(tiny_logp, dtype=np.float64)
    clock = np.asarray(phase, dtype=np.float64)
    if (
        values.ndim != 3
        or values.shape[1:] != (NODE_COUNT, len(ACTIVITY_IDS))
        or clock.shape != (len(values),)
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(clock))
    ):
        raise ValueError("paid tiny union must be finite [window,3,12] plus phase")
    return np.column_stack((values.reshape(len(values), -1), clock))


def fit_conditional_knn(
    features: np.ndarray, utilities: np.ndarray, *, neighbors: int
) -> FittedConditionalKNN:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(utilities, dtype=np.float64)
    if (
        x.ndim != 2
        or y.shape != (len(x), NODE_COUNT)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or isinstance(neighbors, bool)
        or not 1 <= int(neighbors) <= len(x)
    ):
        raise ValueError("conditional kNN fit rows are invalid")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return FittedConditionalKNN(mean, scale, (x - mean) / scale, y.copy(), int(neighbors))


def predict_conditional_utilities(
    fitted: FittedConditionalKNN, features: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray(features, dtype=np.float64)
    if (
        query.ndim != 2
        or query.shape[1] != len(fitted.feature_mean)
        or not np.all(np.isfinite(query))
    ):
        raise ValueError("conditional kNN query rows are invalid")
    normalized = (query - fitted.feature_mean) / fitted.feature_scale
    output = np.empty((len(query), NODE_COUNT), dtype=np.float64)
    mean_distances = np.empty(len(query), dtype=np.float64)
    train_squared = np.sum(np.square(fitted.normalized_features), axis=1)
    for start in range(0, len(query), 128):
        batch = normalized[start : start + 128]
        distances = (
            np.sum(np.square(batch), axis=1)[:, None]
            + train_squared[None, :]
            - 2.0 * batch @ fitted.normalized_features.T
        )
        np.maximum(distances, 0.0, out=distances)
        nearest = np.argpartition(distances, fitted.neighbors - 1, axis=1)[:, : fitted.neighbors]
        for row, indices in enumerate(nearest):
            absolute = start + row
            output[absolute] = fitted.utilities[indices].mean(axis=0)
            mean_distances[absolute] = float(distances[row, indices].mean())
    return output, mean_distances


def _case(
    data: SensorGraphData,
    windows: MHealthComputeWindows,
    held_subject: int,
    config: Mapping[str, Any],
    base_config: Mapping[str, Any],
) -> dict[str, Any]:
    labels = mhealth_activity_labels(windows)
    outer_subjects = tuple(subject for subject in SUBJECTS if subject != held_subject)
    feature_rows, utility_rows = [], []
    subject_rows, label_rows, prediction_rows = [], [], []
    base_seed = int(base_config["models"]["base_seed"])
    for inner_subject in outer_subjects:
        inner_train = tuple(subject for subject in outer_subjects if subject != inner_subject)
        outputs = base_outputs(
            data,
            windows,
            inner_train,
            base_config,
            seed=base_seed + held_subject * 1000 + inner_subject,
        )
        rows = np.flatnonzero(windows.subjects == inner_subject)
        feature_rows.append(
            paid_tiny_union_features(
                outputs.tiny_logp[rows], window_phase(windows.ordinals[rows])
            )
        )
        utility_rows.append(true_action_utilities(outputs.action_logp, labels)[rows])
        subject_rows.append(windows.subjects[rows])
        label_rows.append(labels[rows])
        prediction_rows.append(np.argmax(outputs.action_logp[rows], axis=2))
    fit_features = np.concatenate(feature_rows)
    fit_utilities = np.concatenate(utility_rows)
    fit_subjects = np.concatenate(subject_rows)
    fit_labels = np.concatenate(label_rows)
    fit_predictions = np.concatenate(prediction_rows)
    static_errors = np.asarray([
        subject_macro_fixed_error(fit_predictions, fit_labels, fit_subjects, node)
        for node in range(NODE_COUNT)
    ])
    static_node = int(np.argmin(static_errors))
    fitted = fit_conditional_knn(
        fit_features, fit_utilities, neighbors=int(config["method"]["neighbors"])
    )
    final = base_outputs(data, windows, outer_subjects, base_config, seed=base_seed)
    rows = np.flatnonzero(windows.subjects == held_subject)
    held_labels = labels[rows]
    held_action_logp = final.action_logp[rows]
    action_predictions = np.argmax(held_action_logp, axis=2)
    fixed_errors = np.asarray([
        balanced_error(action_predictions[:, node], held_labels) for node in range(NODE_COUNT)
    ])
    held_fixed = int(np.argmin(fixed_errors))
    query = paid_tiny_union_features(
        final.tiny_logp[rows], window_phase(windows.ordinals[rows])
    )
    estimated, neighbor_distance = predict_conditional_utilities(fitted, query)
    candidate = np.argmax(estimated, axis=1).astype(np.int8)
    probability = np.exp(final.tiny_logp[rows])
    actions = {
        "outer_train_static_k1": np.full(len(rows), static_node, dtype=np.int8),
        "tiny_entropy_k1": np.argmax(
            -np.sum(probability * final.tiny_logp[rows], axis=2), axis=1
        ).astype(np.int8),
        "round_robin_k1": (windows.ordinals[rows] % NODE_COUNT).astype(np.int8),
        "paid_tiny_union_aco_k1": candidate,
        "held_subject_best_fixed_k1": np.full(len(rows), held_fixed, dtype=np.int8),
        "same_window_label_oracle_k1": oracle_actions(
            action_predictions, held_labels, held_fixed
        ),
        "within_segment_shifted_candidate": shift_within_segments(
            candidate, windows.segments[rows]
        ),
    }
    arms = {
        name: action_metric(held_action_logp, held_labels, action)
        for name, action in actions.items()
    }
    arms["all_tiny"] = {
        "balanced_error": balanced_error(
            np.argmax(final.tiny_logp[rows].sum(axis=1), axis=1), held_labels
        )
    }
    arms["all_rich"] = {
        "balanced_error": balanced_error(
            np.argmax(final.rich_logp[rows].sum(axis=1), axis=1), held_labels
        )
    }
    true_best = np.argmax(true_action_utilities(held_action_logp, held_labels), axis=1)
    arms["paid_tiny_union_aco_k1"].update({
        "schedule_sha256": schedule_sha256(candidate),
        "change_from_static_fraction": float(np.mean(candidate != static_node)),
        "true_utility_argmax_agreement": float(np.mean(candidate == true_best)),
        "mean_neighbor_squared_distance": float(neighbor_distance.mean()),
    })
    arms["within_segment_shifted_candidate"]["schedule_sha256"] = schedule_sha256(
        actions["within_segment_shifted_candidate"]
    )
    return {
        "held_subject": held_subject,
        "window_count": len(rows),
        "nested_oof_windows": len(fit_features),
        "train_static_node": NODE_IDS[static_node],
        "held_best_fixed_node": NODE_IDS[held_fixed],
        "aco": {
            "neighbors": fitted.neighbors,
            "feature_dim": fit_features.shape[1],
            "fit_rows": len(fit_features),
        },
        "common_classifier_work": {
            "sensing_nodes_per_window": 3,
            "tiny_forwards_per_window": 3,
            "rich_forwards_per_window": 1,
            "classifier_macs_per_window": 5700,
        },
        "sequential_candidate_communication": {
            "initial_tiny_logit_elements": 36,
            "rich_request_commands": 1,
            "rich_response_logit_elements": 12,
            "extra_round_trip_latency_accounted": False,
        },
        "arms": arms,
    }


def _mean(cases: Sequence[Mapping[str, Any]], arm: str) -> float:
    return math.fsum(float(case["arms"][arm]["balanced_error"]) for case in cases) / len(cases)


def run_mhealth_paid_tiny_union_aco(
    config: Mapping[str, Any],
    base_config: Mapping[str, Any],
    data_root: str | None = None,
    progress=None,
) -> dict[str, Any]:
    parsed = validate_aco_config(config)
    base = validate_pilot_config(base_config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_mhealth_dataset(data_root)
    windows = build_mhealth_compute_windows(data)
    cases = []
    for held in SUBJECTS:
        if progress is not None:
            progress(held)
        cases.append(_case(data, windows, held, parsed, base))
    control_means = {arm: _mean(cases, arm) for arm in EXECUTABLE_ARMS}
    reference_arm = min(
        EXECUTABLE_ARMS,
        key=lambda arm: (control_means[arm], EXECUTABLE_ARMS.index(arm)),
    )
    reference = control_means[reference_arm]
    candidate = _mean(cases, "paid_tiny_union_aco_k1")
    oracle = _mean(cases, "same_window_label_oracle_k1")
    shifted = _mean(cases, "within_segment_shifted_candidate")
    gain = (reference - candidate) / reference
    wins = sum(
        case["arms"]["paid_tiny_union_aco_k1"]["balanced_error"]
        < case["arms"][reference_arm]["balanced_error"] - 1e-12
        for case in cases
    )
    oracle_gap = reference - oracle
    recovery = (reference - candidate) / oracle_gap if oracle_gap > 0 else 0.0
    action_change = math.fsum(
        case["arms"]["paid_tiny_union_aco_k1"]["change_from_static_fraction"]
        for case in cases
    ) / len(cases)
    removed_gain = (shifted - candidate) / (reference - candidate) if reference > candidate else 0.0
    gates = {
        "candidate_relative_gain_ge_5pct": gain >= parsed["gate"]["minimum_relative_gain"],
        "candidate_subject_wins_ge_5of6": wins >= parsed["gate"]["minimum_subject_wins"],
        "oracle_headroom_recovery_ge_20pct": recovery >= parsed["gate"]["minimum_oracle_headroom_recovery"],
        "action_change_ge_2pct": action_change >= parsed["gate"]["minimum_action_change_fraction"],
        "shift_removes_half_gain": removed_gain >= parsed["gate"]["minimum_shift_removed_gain_fraction"],
    }
    passed = all(gates.values())
    return {
        "schema": "autorole.mhealth_paid_tiny_union_aco_result.v1",
        "task_id": parsed["task_id"],
        "decision": parsed["decision"]["pass" if passed else "fail"],
        "gates": gates,
        "summary": {
            "window_count": len(windows.subjects),
            "reference_arm": reference_arm,
            "reference_balanced_error": reference,
            "candidate_balanced_error": candidate,
            "candidate_relative_gain": gain,
            "candidate_subject_wins": wins,
            "oracle_balanced_error": oracle,
            "oracle_headroom_recovery": recovery,
            "candidate_action_change_fraction": action_change,
            "shifted_candidate_balanced_error": shifted,
            "shift_removed_gain_fraction": removed_gain,
        },
        "cases": cases,
        "source_boundary": {
            "archive_sha256": ARCHIVE_SHA256,
            "opened_subjects": list(SUBJECTS),
            "sealed_subjects": list(SEALED_SUBJECTS),
            "sealed_subject_members_opened": False,
        },
        "information_boundary": {
            "candidate_input": list(parsed["method"]["input"]),
            "forbidden_input": list(parsed["method"]["forbidden_input"]),
            "current_label_at_inference": False,
            "rich_output_before_action": False,
            "extra_request_latency_accounted": False,
            "admission_eligible": False,
            "hardware": False,
        },
    }


__all__ = [
    "FittedConditionalKNN",
    "fit_conditional_knn",
    "paid_tiny_union_features",
    "predict_conditional_utilities",
    "run_mhealth_paid_tiny_union_aco",
    "validate_aco_config",
]
