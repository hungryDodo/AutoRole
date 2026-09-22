"""Fit-only selectors and decoder-independent schedules for the EPA factorial."""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import fixed_masks
from autorole.data.epa_aqs_pm25_causal_acquisition_model import _acquired_score
from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model import local_clock
from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_decoder as masked

ALPHAS = masked.ALPHAS
LAGS = (0, 1, 2, 3, 6, 12, 24)
SELECTORS = ("sentinel_history_pair_utility_ridge", "sentinel_history_task_loss_ridge")
DECODERS = ("inherited_second_largest_severity", "fit_masked_event_probability_ridge")
CONTROLS = (
    "fit_static_responder_pair", "calendar_only_pair_utility_ridge",
    "calendar_only_task_loss_ridge", "fit_sentinel_state_pair_table",
    "age_oldest_responder_pair", "public_staggered_responder_pairs",
)
DIAGNOSTIC = "privileged_all_node_past_task_loss_ridge"
SELECTOR_KEYS = {
    SELECTORS[0]: "sentinel__pair_utility",
    SELECTORS[1]: "sentinel__task_loss",
    CONTROLS[1]: "calendar__pair_utility",
    CONTROLS[2]: "calendar__task_loss",
    DIAGNOSTIC: "all_node__task_loss",
}
FUTURE_UTILITY = "tplus2_future_utility_pair_reference"
FUTURE_LOSS = "tplus2_future_task_loss_pair_reference"
CEILING = "all_node_sensing_ceiling"


def fingerprint(value: object, *extra: object) -> str:
    digest = sha256()
    def add(item):
        if isinstance(item, Mapping):
            for key in sorted(item):
                digest.update(str(key).encode())
                add(item[key])
        elif isinstance(item, np.ndarray):
            digest.update(item.dtype.str.encode())
            digest.update(str(item.shape).encode())
            digest.update(item.tobytes())
        else:
            digest.update(repr(item).encode())
    add(value)
    for item in extra:
        add(item)
    return digest.hexdigest()


def pairs_for(nodes: int, sentinels: Sequence[int]) -> tuple[tuple[int, int], ...]:
    sentinels = tuple(map(int, sentinels))
    if (len(sentinels) != 2 or len(set(sentinels)) != 2
            or any(node < 0 or node >= nodes for node in sentinels)):
        raise ValueError("need two distinct in-range sentinels")
    pairs = tuple(combinations((node for node in range(nodes) if node not in sentinels), 2))
    if not pairs:
        raise ValueError("need at least two responders")
    return pairs


def severity(label: LabelData) -> np.ndarray:
    return np.where(label.node_valid, label.severity, 0.0)


def utility(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.partition(values, values.shape[-1] - 2, axis=-1)[..., -2]


def calendar_features(months, weekdays, hours) -> np.ndarray:
    return np.column_stack((np.ones(len(months)), np.eye(12)[months - 1],
                            np.eye(7)[weekdays], np.eye(24)[hours]))


def selector_features(label, input_nodes, months, weekdays, hours) -> np.ndarray:
    """Severity and validity through t, followed by the known calendar."""
    nodes = tuple(input_nodes)
    values = severity(label)[:, nodes]
    validity = label.node_valid[:, nodes].astype(float)
    blocks = [np.ones((len(months), 1))]
    for lag in LAGS:
        scores, valid = np.zeros_like(values), np.zeros_like(validity)
        if lag == 0:
            scores, valid = values, validity
        elif lag < len(values):
            scores[lag:], valid[lag:] = values[:-lag], validity[:-lag]
        blocks.extend((scores, valid))
    blocks.append(calendar_features(months, weekdays, hours)[:, 1:])
    return np.column_stack(blocks)


def selector_matrix(label, sentinels, family, months, weekdays, hours):
    if family == "calendar":
        return calendar_features(months, weekdays, hours)
    if family not in ("sentinel", "all_node"):
        raise ValueError("unknown selector information family")
    nodes = sentinels if family == "sentinel" else range(label.severity.shape[1])
    return selector_features(label, nodes, months, weekdays, hours)


def selector_predict(item, matrix):
    values = masked.predict(item["model"], matrix[:, 1:], clip=False)
    return np.maximum(values, 0) if item["target"] == "pair_utility" else values


def _static_pair(label, sentinels, pairs):
    valid, risk, onset = fixed_masks(label)
    values = severity(label)
    def rank(pair):
        score = utility(values[:, sentinels + pair])
        return (average_precision(onset, score, risk),
                average_precision(label.field_event, score, valid),
                float(score[onset].mean()) if onset.any() else 0.0,
                -pair[0], -pair[1])
    return max(pairs, key=rank)


def _state_pairs(label, sentinels, pairs, targets, static):
    states = np.argmax(severity(label)[:-2, sentinels], axis=1)
    result = {}
    for index, node in enumerate(sentinels):
        rows = states == index
        result[node] = pairs[int(np.argmax(targets[rows].mean(axis=0)))] if rows.any() else static
    return result


def _schedule(label, plan, schedule, phase, predictions=None, future_losses=None):
    """The single action path used by validation and evaluation replay."""
    if phase not in (0, 1):
        raise ValueError("invalid replay phase")
    count, nodes = label.severity.shape
    pairs, sentinels = tuple(plan["pairs"]), tuple(plan["sentinels"])
    selected = np.tile(np.asarray(plan["static_pair"], dtype=np.int16), (count, 1))
    attempted = np.zeros((count, nodes), dtype=bool)
    last = np.full(nodes, -1, dtype=int)
    values = severity(label)
    ordinal = 0
    for t in range(count):
        attempted[t, list(sentinels) + selected[t].tolist()] = True
        last[attempted[t]] = t
        if t % 2 != phase or t + 2 >= count:
            continue
        if predictions is not None:
            choice = pairs[int(np.argmax(predictions[t]))]
        elif schedule == CONTROLS[0]:
            choice = plan["static_pair"]
        elif schedule == CONTROLS[5]:
            choice = pairs[ordinal % len(pairs)]
        elif schedule == CONTROLS[4]:
            responders = (node for node in range(nodes) if node not in sentinels)
            choice = sorted(sorted(responders, key=lambda node: (last[node], node))[:2])
        elif schedule == CONTROLS[3]:
            state = sentinels[int(np.argmax(values[t, sentinels]))]
            choice = plan["state_pairs"][state]
        elif schedule == FUTURE_UTILITY:
            choice = pairs[int(np.argmax([
                utility(values[t + 2, sentinels + pair]) for pair in pairs
            ]))]
        elif schedule == FUTURE_LOSS and future_losses is not None:
            choice = pairs[int(np.argmin(future_losses[t]))]
        else:
            raise ValueError(f"unknown or unfitted schedule: {schedule}")
        selected[t + 1:t + 3] = choice
        ordinal += 1
    return selected, attempted


def _selector_alpha(trace, label, plan, matrix, target, train, family, target_name,
                    months, weekdays, hours):
    _, risk, onset = fixed_masks(label)
    validation = np.isin(months, (9, 10, 11, 12))
    scores = {}
    for alpha in ALPHAS:
        item = {
            "model": masked.weighted_ridge(matrix[train], target, np.ones(len(train)), alpha),
            "target": target_name, "input": family,
        }
        predictions = selector_predict(item, matrix)
        phase_scores = []
        for phase in (0, 1):
            _, attempts = _schedule(label, plan, "validation", phase, predictions)
            score = (_acquired_score(label, attempts) if target_name == "pair_utility"
                     else masked.decode_attempted(plan["decoder_train"], label, attempts,
                                                  months, weekdays, hours))
            phase_scores.append(float(average_precision(onset, score, risk & validation)))
        scores[alpha] = float(np.mean(phase_scores))
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("selector validation has nonfinite AP")
    alpha = min(ALPHAS, key=lambda value: (-scores[value], value))
    return {"alpha": float(alpha), "target": target_name, "input": family,
            "validation_onset_AP": {str(key): value for key, value in scores.items()}}


def fit_factorial_plan(trace: EPAAQSFieldTrace, label: LabelData,
                       sentinels: Sequence[int], offset: int) -> dict[str, object]:
    if len(label.field_event) != 8760 or len(trace.timestamps_gmt) != 8760:
        raise ValueError("factorial fitting requires 8760 local-standard hours")
    return _fit_plan_core(trace, label, sentinels, offset)


def _fit_plan_core(trace, label, sentinels, offset):
    """Shared numerical pipeline; unit fixtures may use a shortened calendar."""
    _, months, weekdays, hours = local_clock(trace, offset)
    sentinels = tuple(map(int, sentinels))
    pairs = pairs_for(label.severity.shape[1], sentinels)
    decisions = np.arange(len(months) - 2)
    train = decisions[(months[:-2] <= 8) & (months[2:] <= 8)]
    values = severity(label)
    pair_targets = np.column_stack([utility(values[2:, sentinels + pair]) for pair in pairs])
    static = _static_pair(label, sentinels, pairs)
    states = _state_pairs(label, sentinels, pairs, pair_targets, static)
    train_folds = ((1, 2), (3, 4), (5, 6), (7, 8))
    decoder_train = masked.fit_nested_decoder(
        label, sentinels, pairs, months, weekdays, hours, train + 2, train_folds,
    )
    loss_train = masked.nested_loss_targets(
        decoder_train, label, train, sentinels, pairs, static, months, weekdays, hours,
    )
    plan = {"fit_deployment": trace.deployment, "fit_year": trace.year,
            "node_ids": trace.node_ids, "alpha_selection_train_rows": int(len(train)),
            "refit_rows": int(len(decisions)),
            "sentinels": sentinels, "pairs": pairs, "static_pair": static,
            "state_pairs": states, "offset": offset, "decoder_train": decoder_train}
    matrices = {family: selector_matrix(label, sentinels, family, months, weekdays, hours)
                for family in ("sentinel", "calendar", "all_node")}
    selectors = {}
    for family, matrix in matrices.items():
        names = ("task_loss",) if family == "all_node" else ("pair_utility", "task_loss")
        for name in names:
            target = pair_targets[train] if name == "pair_utility" else loss_train
            selectors[f"{family}__{name}"] = _selector_alpha(
                trace, label, plan, matrix, target, train, family, name, months, weekdays, hours,
            )
    final_decoder = masked.fit_nested_decoder(
        label, sentinels, pairs, months, weekdays, hours, decisions + 2,
        train_folds + ((9, 10), (11, 12)),
    )
    loss_full = masked.nested_loss_targets(
        final_decoder, label, decisions, sentinels, pairs, static, months, weekdays, hours,
    )
    for item in selectors.values():
        target = pair_targets if item["target"] == "pair_utility" else loss_full
        item["model"] = masked.weighted_ridge(
            matrices[item["input"]][decisions], target, np.ones(len(decisions)), item["alpha"],
        )
        item["fingerprint"] = masked.model_fingerprint(item["model"], item["alpha"])
    plan.update({"selector_models": selectors, "decoder_final": final_decoder,
                 "decoder_fingerprint": final_decoder["fingerprint"],
                 "control_fingerprint": fingerprint(static, states, selectors["calendar__pair_utility"],
                                                     selectors["calendar__task_loss"])})
    plan["plan_fingerprint"] = fingerprint(selectors, final_decoder["fingerprint"],
                                           sentinels, static, states, offset)
    plan["fingerprint"] = plan["plan_fingerprint"]
    return plan


def replay_schedule(trace, label, plan, schedule, phase, *, selector=None):
    """Evaluation inputs are freshly encoded; no fit-year features are retained."""
    month_text, months, weekdays, hours = local_clock(trace, int(plan["offset"]))
    predictions = losses = None
    key = selector or SELECTOR_KEYS.get(schedule)
    if key is not None:
        item = plan["selector_models"][key]
        matrix = selector_matrix(label, plan["sentinels"], item["input"], months, weekdays, hours)
        predictions = selector_predict(item, matrix)
    if schedule == FUTURE_LOSS:
        probabilities = masked.pair_probabilities(
            plan["decoder_final"]["model"], label, np.arange(len(months) - 2),
            plan["sentinels"], plan["pairs"], months, weekdays, hours,
        )
        losses = (probabilities - label.field_event[2:, None]) ** 2
    if schedule == CEILING:
        selected = np.empty((len(months), 0), dtype=np.int16)
        attempted = np.ones_like(label.node_valid)
    else:
        selected, attempted = _schedule(label, plan, schedule, phase, predictions, losses)
    action = fingerprint(selected, attempted)
    switches = np.any(selected[1:] != selected[:-1], axis=1)
    boundaries = np.r_[0, np.flatnonzero(switches) + 1, len(months)]
    dwell = np.diff(boundaries)
    clock = np.arange(len(months))[:, None]
    last = np.maximum.accumulate(np.where(attempted, clock, -1), axis=0)
    responders = [node for node in range(attempted.shape[1]) if node not in plan["sentinels"]]
    age = clock - last[:, responders]
    return {
        "schedule": schedule, "phase": phase, "pairs": selected,
        "attempted": attempted, "score": _acquired_score(label, attempted),
        "months": month_text, "action_fingerprint": action, "action_sha256": action,
        "decision_hours": tuple(range(phase, len(months) - 2, 2)),
        "work": {"attempted_senses": int(attempted.sum()),
                 "successful_current_samples": int((attempted & trace.observed).sum()),
                 "per_node_attempted_senses": attempted.sum(axis=0).astype(int).tolist(),
                 "decisions": len(range(phase, len(months) - 2, 2)),
                 "switches": int(switches.sum()), "dwell_hours_mean": float(dwell.mean()),
                 "dwell_hours_max": int(dwell.max()),
                 "responder_age_hours_mean_over_replay": float(age.mean()),
                 "prediction_MACs_per_decision": (
                     0 if key is None else int(plan["selector_models"][key]["model"]["weights"].size))},
        "admission_eligible": schedule not in (DIAGNOSTIC, FUTURE_LOSS, FUTURE_UTILITY, CEILING),
    }


def decode_schedule(trace, label, plan, schedule, decoder, offset):
    if decoder not in DECODERS:
        raise ValueError("unknown decoder")
    action_before = fingerprint(schedule["pairs"], schedule["attempted"])
    if action_before != schedule["action_fingerprint"]:
        raise ValueError("schedule actions changed after fingerprinting")
    if decoder == DECODERS[0]:
        score, threshold, identity = _acquired_score(label, schedule["attempted"]), 1.0, "inherited"
    else:
        _, months, weekdays, hours = local_clock(trace, offset)
        score = masked.decode_attempted(plan["decoder_final"], label, schedule["attempted"],
                                        months, weekdays, hours)
        threshold = float(plan["decoder_final"]["threshold"])
        identity = plan["decoder_final"]["fingerprint"]
    if fingerprint(schedule["pairs"], schedule["attempted"]) != action_before:
        raise RuntimeError("decoder changed acquisition actions")
    return {"decoder": decoder, "score": score, "threshold": threshold,
            "action_fingerprint": action_before, "decoder_fingerprint": identity,
            "admission_eligible": schedule["admission_eligible"]}


def assert_philadelphia_reuse(selection_2022, replication_2023):
    for key in ("plan_fingerprint", "decoder_fingerprint", "control_fingerprint"):
        left, right = selection_2022.get(key), replication_2023.get(key)
        if not isinstance(left, str) or not left or left != right:
            raise ValueError(f"Philadelphia fit plan is not byte-identical: {key}")
    return True
