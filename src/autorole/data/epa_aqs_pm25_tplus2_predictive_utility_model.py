"""Past-only predictors and causal replay for the EPA t+2 utility preflight."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import timedelta
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import fixed_masks
from autorole.data.epa_aqs_pm25_causal_acquisition_model import _acquired_score
from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision

CANDIDATES = (
    "sentinel_history_pair_utility_ridge",
    "sentinel_history_node_severity_ridge",
)
CONTROLS = (
    "fit_static_responder_pair",
    "calendar_only_pair_utility_ridge",
    "calendar_only_node_severity_ridge",
    "fit_sentinel_state_pair_table",
    "age_oldest_responder_pair",
    "public_staggered_responder_pairs",
)
REFERENCES = ("tplus2_future_utility_pair_reference",)
CEILINGS = ("all_node_sensing_ceiling",)
POLICIES = CANDIDATES + CONTROLS + REFERENCES + CEILINGS
BUDGETED = CANDIDATES + CONTROLS
LAGS = (0, 1, 2, 3, 6, 12, 24)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)

_MODEL_KEYS = {
    "sentinel_history_pair_utility_ridge": "pair",
    "sentinel_history_node_severity_ridge": "node",
    "calendar_only_pair_utility_ridge": "calendar_pair",
    "calendar_only_node_severity_ridge": "calendar_node",
}


def local_clock(
    trace: EPAAQSFieldTrace, offset: int,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    local = tuple(value + timedelta(hours=offset) for value in trace.timestamps_gmt)
    if any(value.year != trace.year for value in local):
        raise ValueError("predictive replay requires one local-standard year")
    return (
        tuple(f"{value.year:04d}-{value.month:02d}" for value in local),
        np.asarray([value.month for value in local], dtype=np.int64),
        np.asarray([value.weekday() for value in local], dtype=np.int64),
        np.asarray([value.hour for value in local], dtype=np.int64),
    )


def _pairs(nodes: int, sentinels: Sequence[int]) -> tuple[tuple[int, int], ...]:
    sentinels = tuple(int(value) for value in sentinels)
    result = tuple(
        combinations(tuple(node for node in range(nodes) if node not in sentinels), 2)
    )
    if len(sentinels) != 2 or len(set(sentinels)) != 2 or not result:
        raise ValueError("predictive preflight needs two sentinels and two responders")
    return result


def _severity(label: LabelData) -> np.ndarray:
    return np.where(label.node_valid, label.severity, 0.0).astype(np.float64)


def _utility(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        if len(values) < 2:
            raise ValueError("pair utility needs at least two values")
        return np.partition(values, len(values) - 2)[-2]
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("pair utility needs at least two columns")
    return np.partition(values, values.shape[1] - 2, axis=1)[:, -2]


def features(
    label: LabelData,
    sentinels: Sequence[int],
    months: np.ndarray,
    weekdays: np.ndarray,
    hours: np.ndarray,
    *,
    calendar_only: bool = False,
) -> np.ndarray:
    """Build rows whose non-calendar inputs are available no later than t."""
    values = _severity(label)[:, tuple(sentinels)]
    blocks: list[np.ndarray] = []
    if not calendar_only:
        for lag in LAGS:
            score = np.zeros_like(values)
            valid = np.zeros_like(values)
            if lag == 0:
                score = values.copy()
                valid = label.node_valid[:, tuple(sentinels)].astype(np.float64)
            else:
                score[lag:] = values[:-lag]
                valid[lag:] = label.node_valid[:-lag, tuple(sentinels)]
            blocks.extend((score, valid))
    blocks.extend(
        (
            np.eye(12, dtype=np.float64)[months - 1],
            np.eye(7, dtype=np.float64)[weekdays],
            np.eye(24, dtype=np.float64)[hours],
        )
    )
    return np.column_stack([np.ones(len(months), dtype=np.float64), *blocks])


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        x.ndim != 2
        or y.ndim not in (1, 2)
        or len(x) != len(y)
        or not len(x)
        or alpha <= 0
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
    ):
        raise ValueError("invalid predictive ridge rows")
    mean = x[:, 1:].mean(axis=0)
    scale = x[:, 1:].std(axis=0)
    scale[scale == 0] = 1.0
    standardized = (x[:, 1:] - mean) / scale
    intercept = y.mean(axis=0)
    centered = y - intercept
    weights = np.linalg.solve(
        standardized.T @ standardized + alpha * np.eye(standardized.shape[1]),
        standardized.T @ centered,
    )
    return {
        "mean": mean,
        "scale": scale,
        "weights": weights,
        "intercept": np.asarray(intercept),
    }


def _predict(model: Mapping[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    result = (
        (x[:, 1:] - model["mean"]) / model["scale"] @ model["weights"]
        + model["intercept"]
    )
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite predictive output")
    return np.maximum(result, 0.0)


def _decode_nodes(
    row: np.ndarray,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    if len(row) <= max(max(pair) for pair in pairs):
        raise ValueError("node predictor omits a trace node")
    return max(
        pairs,
        key=lambda pair: (
            float(_utility(row[list(tuple(sentinels) + pair)])),
            -pair[0],
            -pair[1],
        ),
    )


def _prediction_pair(
    row: np.ndarray,
    key: str,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    if key.endswith("pair"):
        return pairs[int(np.argmax(row))]
    return _decode_nodes(row, sentinels, pairs)


def _static_pair(
    label: LabelData,
    severity: np.ndarray,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    event_valid, onset_risk, onset_truth = fixed_masks(label)

    def key(pair: tuple[int, int]) -> tuple[float, float, float, int, int]:
        score = _utility(severity[:, tuple(sentinels) + pair])
        positive_mean = float(score[onset_truth].mean()) if onset_truth.any() else 0.0
        return (
            average_precision(onset_truth, score, onset_risk),
            average_precision(label.field_event, score, event_valid),
            positive_mean,
            -pair[0],
            -pair[1],
        )

    return max(pairs, key=key)


def _state_pair_table(
    severity: np.ndarray,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    target_pairs: np.ndarray,
    fallback: tuple[int, int],
) -> dict[int, tuple[int, int]]:
    current = severity[:, tuple(sentinels)]
    states = np.argmax(current, axis=1)  # Exact ties choose the lower sentinel index.
    result: dict[int, tuple[int, int]] = {}
    for ordinal, sentinel in enumerate(sentinels):
        mask = states[:-2] == ordinal
        if not mask.any():
            result[int(sentinel)] = fallback
            continue
        means = target_pairs[mask].mean(axis=0)
        result[int(sentinel)] = pairs[int(np.argmax(means))]
    return result


def _plan_core(
    label: LabelData, sentinels: Sequence[int], pairs: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[int, tuple[int, int]]]:
    severity = _severity(label)
    target_nodes = severity[2:]
    target_pairs = np.column_stack(
        [_utility(severity[2:, tuple(sentinels) + pair]) for pair in pairs]
    )
    static = _static_pair(label, severity, sentinels, pairs)
    states = _state_pair_table(severity, sentinels, pairs, target_pairs, static)
    return target_nodes, target_pairs, static, states


def fit_plan(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    sentinels: Sequence[int],
    offset: int,
) -> dict[str, object]:
    """Select alpha conditionally on fit-year months, then refit on all fit rows."""
    if len(label.field_valid) != 8760 or trace.values.shape != label.severity.shape:
        raise ValueError("predictive fitting requires one 8760-hour field")
    months_text, months, weekdays, hours = local_clock(trace, offset)
    sentinels = tuple(int(value) for value in sentinels)
    pairs = _pairs(label.severity.shape[1], sentinels)
    full = features(label, sentinels, months, weekdays, hours)
    calendar = features(
        label, sentinels, months, weekdays, hours, calendar_only=True
    )
    target_nodes, target_pairs, static, state_pairs = _plan_core(
        label, sentinels, pairs
    )
    eligible = np.arange(len(label.field_valid) - 2, dtype=np.int64)
    train = eligible[
        np.isin(months[:-2], np.arange(1, 9))
        & np.isin(months[2:], np.arange(1, 9))
    ]
    validation = np.isin(months, np.arange(9, 13))
    _, onset_risk, onset_truth = fixed_masks(label)
    matrices = {"pair": full, "node": full, "calendar_pair": calendar,
                "calendar_node": calendar}
    targets = {"pair": target_pairs, "node": target_nodes,
               "calendar_pair": target_pairs, "calendar_node": target_nodes}
    policies = {value: key for key, value in _MODEL_KEYS.items()}
    validation_table: dict[str, list[float]] = {key: [] for key in matrices}
    for alpha in ALPHAS:
        for key in matrices:
            model = _fit_ridge(matrices[key][train], targets[key][train], alpha)
            provisional = {
                "sentinels": sentinels,
                "pairs": pairs,
                "static_pair": static,
                "state_pairs": state_pairs,
                "models": {key: model},
            }
            phase_scores: list[float] = []
            for phase in (0, 1):
                result = replay(
                    trace,
                    label,
                    provisional,
                    policies[key],
                    offset,
                    phase,
                    _feature_matrices=(full, calendar),
                )
                phase_scores.append(
                    average_precision(
                        onset_truth, result["score"], onset_risk & validation
                    )
                )
            validation_table[key].append(float(np.mean(phase_scores)))
    selected = {
        key: ALPHAS[int(np.argmax(scores))]
        for key, scores in validation_table.items()
    }
    models = {
        key: _fit_ridge(matrices[key][eligible], targets[key], selected[key])
        for key in matrices
    }
    return {
        "sentinels": sentinels,
        "pairs": pairs,
        "static_pair": static,
        "state_pairs": state_pairs,
        "models": models,
        "alphas": selected,
        "alpha_validation_ap": validation_table,
        "alpha_selection_train_rows": int(len(train)),
        "alpha_selection_validation_mask_hours": int(validation.sum()),
        "refit_rows": int(len(eligible)),
        "months": months_text,
        "sentinel_raw_std": np.std(_severity(label)[:, sentinels], axis=0),
    }


def replay(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    plan: Mapping[str, object],
    policy: str,
    offset: int,
    phase: int,
    *,
    _feature_matrices: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Replay one policy with decisions at t and non-overlapping leases at t+1,t+2."""
    if policy not in POLICIES or phase not in (0, 1):
        raise ValueError("invalid predictive replay")
    steps, nodes = label.severity.shape
    if steps != 8760 or trace.values.shape != label.severity.shape:
        raise ValueError("predictive replay requires one aligned 8760-hour field")
    sentinels = tuple(int(value) for value in plan["sentinels"])
    pairs = tuple(tuple(int(node) for node in pair) for pair in plan["pairs"])
    months, month_numbers, weekdays, hours = local_clock(trace, offset)
    if _feature_matrices is None:
        full = features(label, sentinels, month_numbers, weekdays, hours)
        calendar = features(
            label, sentinels, month_numbers, weekdays, hours, calendar_only=True
        )
    else:
        full, calendar = _feature_matrices
    model_key = _MODEL_KEYS.get(policy)
    predictions: np.ndarray | None = None
    if model_key is not None:
        matrix = calendar if model_key.startswith("calendar") else full
        predictions = _predict(plan["models"][model_key], matrix)

    severity = _severity(label)
    attempted = np.zeros((steps, nodes), dtype=np.bool_)
    selected: list[tuple[int, int]] = [tuple(plan["static_pair"])] * steps
    last_attempt = np.full(nodes, -1, dtype=np.int64)
    responders = tuple(node for node in range(nodes) if node not in sentinels)
    age_total = 0
    age_count = 0
    decision_ordinal = 0
    decision_hours: list[int] = []
    for hour in range(steps):
        if policy == CEILINGS[0]:
            attempted[hour] = True
        else:
            attempted[hour, sentinels + selected[hour]] = True
        last_attempt[attempted[hour]] = hour
        ages = np.asarray(
            [hour - last_attempt[node] if last_attempt[node] >= 0 else hour + 1
             for node in responders],
            dtype=np.int64,
        )
        age_total += int(ages.sum())
        age_count += len(ages)
        if hour % 2 != phase or hour + 2 >= steps:
            continue
        decision_hours.append(hour)
        if policy == "fit_static_responder_pair":
            chosen = tuple(plan["static_pair"])
        elif policy == "public_staggered_responder_pairs":
            chosen = pairs[decision_ordinal % len(pairs)]
        elif policy == "age_oldest_responder_pair":
            ranked = sorted(
                responders,
                key=lambda node: (
                    -(hour - last_attempt[node] if last_attempt[node] >= 0 else hour + 1),
                    node,
                ),
            )
            chosen = tuple(sorted(ranked[:2]))
        elif policy == "fit_sentinel_state_pair_table":
            state = sentinels[int(np.argmax(severity[hour, sentinels]))]
            chosen = tuple(plan["state_pairs"][state])
        elif policy == REFERENCES[0]:
            chosen = max(
                pairs,
                key=lambda pair: (
                    float(_utility(severity[hour + 2, sentinels + pair])),
                    -pair[0],
                    -pair[1],
                ),
            )
        elif policy == CEILINGS[0]:
            chosen = tuple(plan["static_pair"])
        else:
            assert model_key is not None and predictions is not None
            chosen = _prediction_pair(
                predictions[hour], model_key, sentinels, pairs
            )
        selected[hour + 1:hour + 3] = [chosen, chosen]
        decision_ordinal += 1

    score = _acquired_score(label, attempted)
    digest = hashlib.sha256()
    digest.update(policy.encode())
    digest.update(np.asarray([phase], dtype=np.int8).tobytes())
    digest.update(attempted.tobytes())
    digest.update(np.asarray(selected, dtype=np.int16).tobytes())
    dwell: list[int] = []
    for index, pair in enumerate(selected):
        if index == 0 or pair != selected[index - 1]:
            dwell.append(1)
        else:
            dwell[-1] += 1
    work = {
        "attempted_senses": int(attempted.sum()),
        "successful_current_samples": int(np.sum(attempted & trace.observed)),
        "per_node_attempted_senses": attempted.sum(axis=0).astype(int).tolist(),
        "decisions": len(decision_hours),
        "switches": sum(left != right for left, right in zip(selected, selected[1:])),
        "dwell_hours_mean": float(np.mean(dwell)),
        "dwell_hours_max": max(dwell),
        "responder_age_hours_mean_over_replay": age_total / max(age_count, 1),
        "prediction_MACs_per_decision": (
            0
            if model_key is None
            else int(np.asarray(plan["models"][model_key]["weights"]).size)
        ),
    }
    return {
        "policy": policy,
        "phase": phase,
        "attempted": attempted,
        "score": score,
        "months": months,
        "pairs": tuple(selected),
        "decision_hours": tuple(decision_hours),
        "action_sha256": digest.hexdigest(),
        "work": work,
        "admission_eligible": policy in BUDGETED,
        "uses_privileged_future_reference": policy in REFERENCES,
    }


def mechanism_check(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    plan: Mapping[str, object],
    policy: str,
    offset: int,
    phase: int,
) -> dict[str, object]:
    """Probe action causality without placing intervention replays in metrics."""
    if policy not in CANDIDATES:
        raise ValueError("mechanism checks apply only to predictive candidates")
    baseline = replay(trace, label, plan, policy, offset, phase)
    sentinels = tuple(int(value) for value in plan["sentinels"])
    pairs = tuple(tuple(int(node) for node in pair) for pair in plan["pairs"])
    model_key = _MODEL_KEYS[policy]
    _, months, weekdays, hours = local_clock(trace, offset)
    matrix = features(label, sentinels, months, weekdays, hours)
    predictions = _predict(plan["models"][model_key], matrix)
    magnitude = np.maximum(1.0, np.asarray(plan["sentinel_raw_std"])) * 10.0
    found: dict[str, object] | None = None
    altered_label: LabelData | None = None

    # A score observed at decision t can affect this and later same-phase decisions
    # through any declared lag.  Screen those individual rows cheaply, then perform
    # one full replay for the first deterministic action-changing probe.
    for hour in range(phase, len(label.field_valid) - 2, 2):
        for ordinal, node in enumerate(sentinels):
            if not label.node_valid[hour, node]:
                continue
            affected: tuple[int, tuple[int, int], tuple[int, int]] | None = None
            for lag_index, lag in enumerate(LAGS):
                decision = hour + lag
                if (
                    decision >= len(label.field_valid) - 2
                    or decision % 2 != phase
                ):
                    continue
                baseline_choice = _prediction_pair(
                    predictions[decision], model_key, sentinels, pairs
                )
                changed_row = matrix[decision:decision + 1].copy()
                score_column = 1 + lag_index * 4 + ordinal
                changed_row[0, score_column] += magnitude[ordinal]
                changed_choice = _prediction_pair(
                    _predict(plan["models"][model_key], changed_row)[0],
                    model_key,
                    sentinels,
                    pairs,
                )
                if changed_choice != baseline_choice:
                    affected = (decision, baseline_choice, changed_choice)
                    break
            if affected is None:
                continue
            changed = label.severity.copy()
            changed[hour, node] += magnitude[ordinal]
            changed.setflags(write=False)
            altered_label = replace(label, severity=changed)
            altered = replay(trace, altered_label, plan, policy, offset, phase)
            differences = [
                index
                for index, (left, right) in enumerate(
                    zip(altered["pairs"], baseline["pairs"])
                )
                if left != right
            ]
            found = {
                "decision_hour": hour,
                "first_action_changing_decision_hour": affected[0],
                "sentinel": node,
                "magnitude": float(magnitude[ordinal]),
                "baseline_choice": list(affected[1]),
                "changed_choice": list(affected[2]),
                "action_difference_hours": differences,
                "prefix_invariant_through_t": all(index > hour for index in differences),
                "first_possible_change_is_tplus1": bool(
                    differences and min(differences) >= hour + 1
                ),
            }
            break
        if found is not None:
            break

    future: dict[str, object] | None = None
    if found is not None:
        future_hour = int(found["decision_hour"]) + 2
        if future_hour + 2 < len(label.field_valid):
            node = int(found["sentinel"])
            changed = label.severity.copy()
            changed[future_hour, node] += float(found["magnitude"])
            changed.setflags(write=False)
            future_replay = replay(
                trace, replace(label, severity=changed), plan, policy, offset, phase
            )
            invariant = all(
                future_replay["pairs"][index] == baseline["pairs"][index]
                for index in range(future_hour + 1)
            )
            future = {
                "decision_hour": future_hour,
                "sentinel": node,
                "prefix_invariant_through_future_decision": invariant,
            }

    responder_nodes = [
        node for node in range(label.severity.shape[1]) if node not in sentinels
    ]
    responder_changed = label.severity.copy()
    responder_changed[:, responder_nodes] += 1000.0
    responder_changed.setflags(write=False)
    responder_replay = replay(
        trace,
        replace(label, severity=responder_changed),
        plan,
        policy,
        offset,
        phase,
    )
    responders_invariant = baseline["pairs"] == responder_replay["pairs"]
    passed = bool(
        found is not None
        and found["prefix_invariant_through_t"]
        and found["first_possible_change_is_tplus1"]
        and future is not None
        and future["prefix_invariant_through_future_decision"]
        and responders_invariant
    )
    return {
        "policy": policy,
        "phase": phase,
        "sentinel_history_intervention": found,
        "future_feature_intervention": future,
        "unsensed_responder_values_do_not_change_actions": responders_invariant,
        "pass": passed,
    }
