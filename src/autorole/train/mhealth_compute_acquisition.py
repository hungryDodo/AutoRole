"""Train-only shared local compute-acquisition pilot on MHEALTH subjects 1--6."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from autorole.data.mhealth import (
    ARCHIVE_SHA256,
    NODE_IDS,
    SEALED_SUBJECTS,
    SUBJECTS,
    load_mhealth_dataset,
)
from autorole.data.types import SensorGraphData
from autorole.train.compute_acquisition_models import (
    FittedClassifier,
    counterfactual_action_log_probabilities,
    fit_classifier,
    fit_value_bidder,
    local_bidder_features,
    predict_log_probabilities,
    predict_value_bids,
    true_action_utilities,
)
from autorole.train.mhealth_compute_windows import (
    ACTIVITY_IDS,
    NODE_COUNT,
    TEMPORAL_BINS,
    WINDOW_STEPS,
    MHealthComputeWindows,
    build_mhealth_compute_windows,
    fit_mhealth_channel_stats,
    mhealth_activity_labels,
    normalized_mhealth_compute_features,
)


EXECUTABLE_ARMS = (
    "outer_train_static_k1",
    "tiny_entropy_k1",
    "round_robin_k1",
)


@dataclass(frozen=True)
class BaseOutputs:
    tiny_features: np.ndarray
    rich_features: np.ndarray
    tiny_logp: np.ndarray
    rich_logp: np.ndarray
    action_logp: np.ndarray
    tiny_model: FittedClassifier
    rich_model: FittedClassifier


def _exact_keys(value: object, expected: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{name} keys changed")
    return value


def validate_pilot_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the one bounded recipe without introducing an approval system."""

    root = _exact_keys(
        config,
        {
            "schema",
            "task_id",
            "source",
            "task",
            "models",
            "selector",
            "controls",
            "gate",
            "decision",
        },
        "pilot config",
    )
    if (
        root["schema"] != "autorole.mhealth_compute_acquisition_pilot.v1"
        or root["task_id"] != "mhealth-shared-local-compute-acquisition-pilot-v1"
    ):
        raise ValueError("pilot identity changed")
    source = _exact_keys(
        root["source"],
        {"dataset", "archive_sha256", "opened_subjects", "forbidden_subjects", "nodes", "channels"},
        "source",
    )
    if (
        source["dataset"] != "mhealth"
        or source["archive_sha256"] != ARCHIVE_SHA256
        or tuple(source["opened_subjects"]) != SUBJECTS
        or tuple(source["forbidden_subjects"]) != SEALED_SUBJECTS
        or tuple(source["nodes"]) != NODE_IDS
        or tuple(source["channels"]) != ("accel_x", "accel_y", "accel_z")
    ):
        raise ValueError("MHEALTH source boundary changed")
    task = _exact_keys(
        root["task"],
        {"label", "activity_ids", "window_steps", "window_stride", "reset_on", "primary_metric"},
        "task",
    )
    if (
        task["label"] != "activity"
        or tuple(task["activity_ids"]) != ACTIVITY_IDS
        or task["window_steps"] != WINDOW_STEPS
        or task["window_stride"] != WINDOW_STEPS
        or tuple(task["reset_on"]) != ("subject_boundary", "unlabeled_gap", "activity_change")
        or task["primary_metric"] != "equal_subject_macro_balanced_error"
    ):
        raise ValueError("MHEALTH task semantics changed")
    models = _exact_keys(
        root["models"],
        {
            "normalization", "temporal_bins", "tiny", "rich", "epochs", "batch_size",
            "learning_rate", "weight_decay", "base_seed", "selector_seed",
        },
        "models",
    )
    if (
        models["normalization"] != "outer_train_subjects_only"
        or models["temporal_bins"] != TEMPORAL_BINS
        or models["epochs"] != 20
        or models["batch_size"] != 512
        or models["learning_rate"] != 0.003
        or models["weight_decay"] != 0.0001
        or models["base_seed"] != 20260826
        or models["selector_seed"] != 20260901
    ):
        raise ValueError("base model recipe changed")
    if models["tiny"] != {
        "input_dim": 9, "hidden": 0, "output_dim": 12,
        "parameters": 120, "macs_per_node": 108,
    } or models["rich"] != {
        "input_dim": 72, "hidden": 64, "output_dim": 12,
        "parameters": 5452, "macs_per_node": 5376,
    }:
        raise ValueError("tiny/rich model shape changed")
    selector = _exact_keys(
        root["selector"],
        {
            "type", "outer_split", "utility_targets", "input", "forbidden_input",
            "hidden", "epochs", "batch_size", "learning_rate", "weight_decay",
            "target", "action", "seed_derivation",
        },
        "selector",
    )
    if (
        selector["type"] != "shared_local_oof_value_bidder"
        or selector["outer_split"] != "leave_one_subject_out"
        or selector["utility_targets"] != "inner_leave_one_subject_out"
        or tuple(selector["input"]) != (
            "own_normalized_tiny_moments", "own_tiny_log_probabilities",
            "own_tiny_entropy", "own_tiny_top1_margin", "public_window_phase",
        )
        or tuple(selector["forbidden_input"]) != (
            "current_activity_label", "peer_features", "peer_logits",
            "current_rich_output", "future_values", "held_subject_fit_rows",
            "sealed_subjects",
        )
        or selector["hidden"] != 32
        or selector["epochs"] != 40
        or selector["batch_size"] != 1024
        or selector["learning_rate"] != 0.003
        or selector["weight_decay"] != 0.0001
        or selector["target"] != "negative_counterfactual_fused_cross_entropy"
        or selector["action"] != "exact_k1_rich_node"
        or selector["seed_derivation"]
        != "outer_base_exact_inner_base_plus_outer_times_1000_plus_inner_rich_plus_10000"
    ):
        raise ValueError("selector recipe or information boundary changed")
    controls = _exact_keys(root["controls"], {"executable", "diagnostic", "alignment"}, "controls")
    if (
        tuple(controls["executable"]) != EXECUTABLE_ARMS
        or tuple(controls["diagnostic"]) != (
            "all_tiny", "all_rich", "held_subject_best_fixed_k1",
            "same_window_label_oracle_k1",
        )
        or controls["alignment"] != "within_segment_nonzero_action_shift"
    ):
        raise ValueError("control roster changed")
    gate = _exact_keys(
        root["gate"],
        {
            "minimum_relative_gain", "minimum_subject_wins", "total_subjects",
            "minimum_oracle_headroom_recovery", "minimum_action_change_fraction",
            "minimum_shift_removed_gain_fraction", "historical_reproduction_tolerance",
        },
        "gate",
    )
    if gate != {
        "minimum_relative_gain": 0.05,
        "minimum_subject_wins": 5,
        "total_subjects": 6,
        "minimum_oracle_headroom_recovery": 0.20,
        "minimum_action_change_fraction": 0.02,
        "minimum_shift_removed_gain_fraction": 0.50,
        "historical_reproduction_tolerance": 1e-9,
    }:
        raise ValueError("pilot gates changed")
    decision = _exact_keys(root["decision"], {"pass", "fail", "scope"}, "decision")
    if decision != {
        "pass": "REPLICATE_SHARED_LOCAL_COMPUTE_ACQUISITION_ON_PAMAP2",
        "fail": "REJECT_SHARED_LOCAL_COMPUTE_ACQUISITION_V1",
        "scope": "train_only_exploratory_task_headroom_no_network_or_hardware",
    }:
        raise ValueError("pilot decision boundary changed")
    return dict(root)


def base_outputs(
    data: SensorGraphData,
    windows: MHealthComputeWindows,
    train_subjects: tuple[int, ...],
    config: Mapping[str, Any],
    *,
    seed: int,
) -> BaseOutputs:
    stats = fit_mhealth_channel_stats(data, train_subjects)
    tiny_features = normalized_mhealth_compute_features(windows, stats, rich=False)
    rich_features = normalized_mhealth_compute_features(windows, stats, rich=True)
    labels = mhealth_activity_labels(windows)
    train = np.flatnonzero(np.isin(windows.subjects, train_subjects))
    recipe = config["models"]
    common = {
        "class_count": len(ACTIVITY_IDS),
        "epochs": int(recipe["epochs"]),
        "batch_size": int(recipe["batch_size"]),
        "learning_rate": float(recipe["learning_rate"]),
        "weight_decay": float(recipe["weight_decay"]),
    }
    tiny = fit_classifier(
        tiny_features, labels, train,
        hidden=int(recipe["tiny"]["hidden"]), seed=seed, **common,
    )
    rich = fit_classifier(
        rich_features, labels, train,
        hidden=int(recipe["rich"]["hidden"]), seed=seed + 10_000, **common,
    )
    tiny_logp = predict_log_probabilities(tiny, tiny_features)
    rich_logp = predict_log_probabilities(rich, rich_features)
    return BaseOutputs(
        tiny_features=tiny_features,
        rich_features=rich_features,
        tiny_logp=tiny_logp,
        rich_logp=rich_logp,
        action_logp=counterfactual_action_log_probabilities(tiny_logp, rich_logp),
        tiny_model=tiny,
        rich_model=rich,
    )


def balanced_error(prediction: np.ndarray, labels: np.ndarray) -> float:
    predicted = np.asarray(prediction)
    target = np.asarray(labels)
    if predicted.shape != target.shape or not len(target):
        raise ValueError("balanced-error rows are invalid")
    values = [float(np.mean(predicted[target == code] != code)) for code in np.unique(target)]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("balanced error has no finite classes")
    return math.fsum(values) / len(values)


def action_metric(action_logp: np.ndarray, labels: np.ndarray, actions: np.ndarray) -> dict[str, Any]:
    action = np.asarray(actions, dtype=np.int64)
    if action.shape != (len(labels),) or np.any((action < 0) | (action >= NODE_COUNT)):
        raise ValueError("exact-K1 actions are invalid")
    predictions = np.argmax(action_logp[np.arange(len(action)), action], axis=1)
    return {
        "balanced_error": balanced_error(predictions, labels),
        "window_error": float(np.mean(predictions != labels)),
        "action_counts": [int(np.count_nonzero(action == node)) for node in range(NODE_COUNT)],
    }


def subject_macro_fixed_error(
    predictions: np.ndarray, labels: np.ndarray, subjects: np.ndarray, node: int
) -> float:
    return math.fsum(
        balanced_error(predictions[subjects == subject, node], labels[subjects == subject])
        for subject in np.unique(subjects)
    ) / len(np.unique(subjects))


def window_phase(ordinals: np.ndarray) -> np.ndarray:
    values = np.asarray(ordinals, dtype=np.float64)
    return values / (values + 1.0)


def oracle_actions(predictions: np.ndarray, labels: np.ndarray, held_fixed: int) -> np.ndarray:
    actions = np.full(len(labels), held_fixed, dtype=np.int8)
    for row in np.flatnonzero(predictions[:, held_fixed] != labels):
        correct = np.flatnonzero(predictions[row] == labels[row])
        if len(correct):
            actions[row] = int(correct[0])
    return actions


def shift_within_segments(actions: np.ndarray, segments: np.ndarray) -> np.ndarray:
    shifted = np.asarray(actions, dtype=np.int8).copy()
    for segment in np.unique(segments):
        rows = np.flatnonzero(segments == segment)
        if len(rows) > 1:
            shifted[rows] = np.roll(shifted[rows], 1)
    return shifted


def schedule_sha256(actions: np.ndarray) -> str:
    values = np.ascontiguousarray(actions, dtype="<i2")
    digest = hashlib.sha256(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def _case(
    data: SensorGraphData,
    windows: MHealthComputeWindows,
    held_subject: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    labels = mhealth_activity_labels(windows)
    outer_subjects = tuple(subject for subject in SUBJECTS if subject != held_subject)
    oof_feature_rows, oof_utility_rows = [], []
    oof_subject_rows, oof_label_rows, oof_prediction_rows = [], [], []
    base_seed = int(config["models"]["base_seed"])
    for inner_subject in outer_subjects:
        inner_train = tuple(subject for subject in outer_subjects if subject != inner_subject)
        outputs = base_outputs(
            data, windows, inner_train, config,
            seed=base_seed + held_subject * 1000 + inner_subject,
        )
        rows = np.flatnonzero(windows.subjects == inner_subject)
        features = local_bidder_features(
            outputs.tiny_features[rows], outputs.tiny_logp[rows], window_phase(windows.ordinals[rows])
        )
        utilities = true_action_utilities(outputs.action_logp, labels)[rows]
        oof_feature_rows.append(features)
        oof_utility_rows.append(utilities)
        oof_subject_rows.append(windows.subjects[rows])
        oof_label_rows.append(labels[rows])
        oof_prediction_rows.append(np.argmax(outputs.action_logp[rows], axis=2))
    bidder_features = np.concatenate(oof_feature_rows)
    bidder_utilities = np.concatenate(oof_utility_rows)
    bidder_subjects = np.concatenate(oof_subject_rows)
    bidder_labels = np.concatenate(oof_label_rows)
    oof_predictions = np.concatenate(oof_prediction_rows)
    static_errors = np.asarray([
        subject_macro_fixed_error(
            oof_predictions, bidder_labels, bidder_subjects, node
        )
        for node in range(NODE_COUNT)
    ])
    static_node = int(np.argmin(static_errors))
    selector = config["selector"]
    bidder = fit_value_bidder(
        bidder_features,
        bidder_utilities,
        bidder_subjects,
        bidder_labels,
        hidden=int(selector["hidden"]),
        epochs=int(selector["epochs"]),
        batch_size=int(selector["batch_size"]),
        learning_rate=float(selector["learning_rate"]),
        weight_decay=float(selector["weight_decay"]),
        seed=int(config["models"]["selector_seed"]) + held_subject,
    )
    final = base_outputs(
        data, windows, outer_subjects, config,
        seed=base_seed,
    )
    rows = np.flatnonzero(windows.subjects == held_subject)
    held_labels = labels[rows]
    held_action_logp = final.action_logp[rows]
    action_predictions = np.argmax(held_action_logp, axis=2)
    held_fixed_errors = np.asarray([
        balanced_error(action_predictions[:, node], held_labels)
        for node in range(NODE_COUNT)
    ])
    held_fixed = int(np.argmin(held_fixed_errors))
    held_features = local_bidder_features(
        final.tiny_features[rows], final.tiny_logp[rows], window_phase(windows.ordinals[rows])
    )
    candidate_actions = np.argmax(predict_value_bids(bidder, held_features), axis=1).astype(np.int8)
    probability = np.exp(final.tiny_logp[rows])
    entropy_actions = np.argmax(
        -np.sum(probability * final.tiny_logp[rows], axis=2), axis=1
    ).astype(np.int8)
    actions = {
        "outer_train_static_k1": np.full(len(rows), static_node, dtype=np.int8),
        "tiny_entropy_k1": entropy_actions,
        "round_robin_k1": (windows.ordinals[rows] % NODE_COUNT).astype(np.int8),
        "shared_local_value_bidder_k1": candidate_actions,
        "held_subject_best_fixed_k1": np.full(len(rows), held_fixed, dtype=np.int8),
        "same_window_label_oracle_k1": oracle_actions(
            action_predictions, held_labels, held_fixed
        ),
        "within_segment_shifted_candidate": shift_within_segments(
            candidate_actions, windows.segments[rows]
        ),
    }
    arms = {
        name: action_metric(held_action_logp, held_labels, action)
        for name, action in actions.items()
    }
    all_tiny_prediction = np.argmax(final.tiny_logp[rows].sum(axis=1), axis=1)
    all_rich_prediction = np.argmax(final.rich_logp[rows].sum(axis=1), axis=1)
    arms["all_tiny"] = {
        "balanced_error": balanced_error(all_tiny_prediction, held_labels),
        "window_error": float(np.mean(all_tiny_prediction != held_labels)),
    }
    arms["all_rich"] = {
        "balanced_error": balanced_error(all_rich_prediction, held_labels),
        "window_error": float(np.mean(all_rich_prediction != held_labels)),
    }
    arms["shared_local_value_bidder_k1"]["schedule_sha256"] = schedule_sha256(candidate_actions)
    arms["shared_local_value_bidder_k1"]["change_from_static_fraction"] = float(
        np.mean(candidate_actions != static_node)
    )
    arms["within_segment_shifted_candidate"]["schedule_sha256"] = schedule_sha256(
        actions["within_segment_shifted_candidate"]
    )
    return {
        "held_subject": held_subject,
        "window_count": len(rows),
        "train_static_node": NODE_IDS[static_node],
        "held_best_fixed_node": NODE_IDS[held_fixed],
        "nested_oof_windows": len(bidder_labels),
        "models": {
            "tiny": {
                "state_sha256": final.tiny_model.state_sha256,
                "final_train_loss": final.tiny_model.final_train_loss,
            },
            "rich": {
                "state_sha256": final.rich_model.state_sha256,
                "final_train_loss": final.rich_model.final_train_loss,
            },
            "bidder": {
                "state_sha256": bidder.state_sha256,
                "final_train_loss": bidder.final_train_loss,
                "feature_dim": int(held_features.shape[2]),
            },
        },
        "common_work": {
            "sensing_nodes_per_window": 3,
            "tiny_forwards_per_window": 3,
            "rich_forwards_per_window": 1,
            "classifier_macs_per_window": 5700,
            "final_payload_logit_elements_per_window": 36,
            "candidate_scalar_bids_per_window": 3,
            "candidate_rich_request_commands_per_window": 1,
        },
        "arms": arms,
    }


def _mean(cases: Sequence[Mapping[str, Any]], arm: str) -> float:
    return math.fsum(float(case["arms"][arm]["balanced_error"]) for case in cases) / len(cases)


def run_mhealth_compute_acquisition_pilot(
    config: Mapping[str, Any], data_root: str | None = None, progress=None
) -> dict[str, Any]:
    parsed = validate_pilot_config(config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_mhealth_dataset(data_root)
    windows = build_mhealth_compute_windows(data)
    cases = []
    for held in SUBJECTS:
        if progress is not None:
            progress(held)
        cases.append(_case(data, windows, held, parsed))
    control_means = {arm: _mean(cases, arm) for arm in EXECUTABLE_ARMS}
    reference_arm = min(EXECUTABLE_ARMS, key=lambda arm: (control_means[arm], EXECUTABLE_ARMS.index(arm)))
    reference = control_means[reference_arm]
    candidate = _mean(cases, "shared_local_value_bidder_k1")
    oracle = _mean(cases, "same_window_label_oracle_k1")
    shifted = _mean(cases, "within_segment_shifted_candidate")
    gain = (reference - candidate) / reference
    wins = sum(
        case["arms"]["shared_local_value_bidder_k1"]["balanced_error"]
        < case["arms"][reference_arm]["balanced_error"] - 1e-12
        for case in cases
    )
    oracle_gap = reference - oracle
    recovery = (reference - candidate) / oracle_gap if oracle_gap > 0 else 0.0
    action_change = math.fsum(
        case["arms"]["shared_local_value_bidder_k1"]["change_from_static_fraction"]
        for case in cases
    ) / len(cases)
    removed_gain = (
        (shifted - candidate) / (reference - candidate)
        if reference > candidate else 0.0
    )
    historical = {
        "all_tiny": _mean(cases, "all_tiny"),
        "all_rich": _mean(cases, "all_rich"),
        "held_subject_best_fixed_k1": _mean(cases, "held_subject_best_fixed_k1"),
        "same_window_label_oracle_k1": oracle,
    }
    expected_historical = {
        "all_tiny": 0.2916396521847948,
        "all_rich": 0.137150670124335,
        "held_subject_best_fixed_k1": 0.16530723553951848,
        "same_window_label_oracle_k1": 0.0613707101710211,
    }
    tolerance = float(parsed["gate"]["historical_reproduction_tolerance"])
    reproduction = all(
        abs(historical[name] - expected) <= tolerance
        for name, expected in expected_historical.items()
    )
    gates = {
        "historical_headroom_reproduced": reproduction,
        "candidate_relative_gain_ge_5pct": gain >= parsed["gate"]["minimum_relative_gain"],
        "candidate_subject_wins_ge_5of6": wins >= parsed["gate"]["minimum_subject_wins"],
        "oracle_headroom_recovery_ge_20pct": recovery >= parsed["gate"]["minimum_oracle_headroom_recovery"],
        "action_change_ge_2pct": action_change >= parsed["gate"]["minimum_action_change_fraction"],
        "shift_removes_half_gain": removed_gain >= parsed["gate"]["minimum_shift_removed_gain_fraction"],
    }
    passed = all(gates.values())
    return {
        "schema": "autorole.mhealth_compute_acquisition_pilot_result.v1",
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
            "historical_metrics": historical,
        },
        "cases": cases,
        "source_boundary": {
            "archive_sha256": ARCHIVE_SHA256,
            "opened_subjects": list(SUBJECTS),
            "sealed_subjects": list(SEALED_SUBJECTS),
            "sealed_subject_members_opened": False,
            "activity_ids": list(ACTIVITY_IDS),
        },
        "information_boundary": {
            "candidate_input": list(parsed["selector"]["input"]),
            "forbidden_input": list(parsed["selector"]["forbidden_input"]),
            "utility_fit": "nested_outer-held-safe inner LOSO counterfactuals",
            "current_label_at_inference": False,
            "peer_state_at_node": False,
            "network_modeled": False,
            "hardware": False,
        },
    }


__all__ = [
    "ACTIVITY_IDS",
    "BaseOutputs",
    "MHealthComputeWindows",
    "action_metric",
    "balanced_error",
    "base_outputs",
    "build_mhealth_compute_windows",
    "oracle_actions",
    "run_mhealth_compute_acquisition_pilot",
    "schedule_sha256",
    "shift_within_segments",
    "subject_macro_fixed_error",
    "validate_pilot_config",
    "window_phase",
]
