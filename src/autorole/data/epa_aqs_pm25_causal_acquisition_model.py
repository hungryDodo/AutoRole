"""Fit and replay model for the EPA causal acquisition feasibility matrix."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import hashlib
from itertools import combinations
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import fixed_masks
from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision


CANDIDATES = (
    "sentinel_identity_conditioned_responder_pair",
    "sentinel_geometry_nearest_responder_pair",
)
CONTROLS = (
    "fit_static_responder_pair",
    "public_staggered_responder_pairs",
    "sentinel_trigger_static_responder_pair",
    "public_periodic_static_responder_pair",
    "fit_weekhour_compiled_static_responder_pair",
)
CEILINGS = (
    "all_node_sensing_ceiling",
    "same_cut_privileged_responder_top2_ceiling",
)
POLICIES = CANDIDATES + CONTROLS + CEILINGS
BUDGETED = CANDIDATES + CONTROLS
ADAPTIVE_CONTROL = CANDIDATES + ("sentinel_trigger_static_responder_pair",)


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, dict):
        raise ValueError(f"EPA causal acquisition {label} must be a mapping")
    return value


def _digest_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def local_clock(trace: EPAAQSFieldTrace, offset_hours: int) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    local = tuple(row + timedelta(hours=offset_hours) for row in trace.timestamps_gmt)
    if any(row.year != trace.year for row in local):
        raise ValueError("EPA causal acquisition trace is not one local-standard year")
    return (
        tuple(f"{row.year:04d}-{row.month:02d}" for row in local),
        np.asarray([row.weekday() for row in local], dtype=np.int64),
        np.asarray([row.hour for row in local], dtype=np.int64),
    )


def sentinel_severities(label: LabelData, sentinels: Sequence[int]) -> np.ndarray:
    selected = np.asarray(tuple(sentinels), dtype=np.int64)
    values = np.where(label.node_valid[:, selected], label.severity[:, selected], 0.0)
    return values.astype(np.float64)


def _second_largest(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("EPA causal acquisition needs at least two score columns")
    return np.partition(values, values.shape[1] - 2, axis=1)[:, -2]


def _continuous_score(label: LabelData, nodes: Sequence[int]) -> np.ndarray:
    selected = np.asarray(tuple(nodes), dtype=np.int64)
    values = np.where(
        label.node_valid[:, selected], label.severity[:, selected], 0.0
    )
    return _second_largest(values)


def _acquired_score(label: LabelData, attempted: np.ndarray) -> np.ndarray:
    legal = np.zeros(attempted.shape, dtype=np.bool_)
    legal[1:] = attempted[:-1] & attempted[1:] & label.node_valid[1:]
    return _second_largest(np.where(legal, label.severity, 0.0))


def _public_pairs(non_sentinels: Sequence[int]) -> tuple[tuple[int, int], ...]:
    result = tuple(combinations(tuple(non_sentinels), 2))
    if not result:
        raise ValueError("EPA causal acquisition has no responder pair")
    return result


def _public_pair(hour: int, pairs: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return pairs[(hour // 2) % len(pairs)]


def _haversine_km(left: np.ndarray, right: np.ndarray) -> float:
    lat1, lon1 = np.radians(left)
    lat2, lon2 = np.radians(right)
    value = (
        np.sin((lat2 - lat1) / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    )
    return float(2.0 * 6371.0 * np.arcsin(np.sqrt(value)))


def _nearest_pair(
    trace: EPAAQSFieldTrace, sentinel: int, non_sentinels: Sequence[int],
) -> tuple[int, int]:
    pair = sorted(
        non_sentinels,
        key=lambda node: (
            _haversine_km(
                trace.coordinates_lat_lon[sentinel], trace.coordinates_lat_lon[node]
            ),
            node,
        ),
    )[:2]
    return tuple(sorted(pair))  # type: ignore[return-value]


def _select_sentinels(label: LabelData) -> tuple[int, int]:
    _, risk, truth = fixed_masks(label)
    best: tuple[tuple[float, int, int], tuple[int, int]] | None = None
    for pair in combinations(range(label.severity.shape[1]), 2):
        score = np.max(sentinel_severities(label, pair), axis=1)
        candidate = ((average_precision(truth, score, risk), -pair[0], -pair[1]), pair)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        raise ValueError("EPA causal acquisition cannot select sentinels")
    return best[1]


def _accepted_requests(requests: np.ndarray) -> tuple[tuple[int, ...], tuple[int, ...]]:
    reserved: set[int] = set()
    accepted: list[int] = []
    denied: list[int] = []
    for hour in np.flatnonzero(requests):
        value = int(hour)
        if value >= len(requests) - 2 or value + 1 in reserved or value + 2 in reserved:
            denied.append(value)
        else:
            accepted.append(value)
            reserved.update((value + 1, value + 2))
    return tuple(accepted), tuple(denied)


def _pair_fit_key(
    label: LabelData, sentinels: tuple[int, int], pair: tuple[int, int],
) -> tuple[float, float, float, int, int]:
    event_valid, onset_risk, onset_truth = fixed_masks(label)
    score = _continuous_score(label, sentinels + pair)
    return (
        average_precision(onset_truth, score, onset_risk),
        average_precision(label.field_event, score, event_valid),
        float(np.mean(score[onset_truth])),
        -pair[0],
        -pair[1],
    )


def fit_mapping(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    offset_hours: int,
    *,
    minimum_rows: int = 48,
    minimum_positives: int = 4,
    minimum_negatives: int = 4,
) -> dict[str, object]:
    """Fit every actor-visible parameter on one fit year."""
    sentinels = _select_sentinels(label)
    non_sentinels = tuple(
        node for node in range(label.severity.shape[1]) if node not in sentinels
    )
    pairs = _public_pairs(non_sentinels)
    _, onset_risk, onset_truth = fixed_masks(label)
    severity = sentinel_severities(label, sentinels)
    sentinel_score = np.max(severity, axis=1)
    negatives = sentinel_score[onset_risk & ~onset_truth]
    if len(negatives) < 48 or not np.all(np.isfinite(negatives)):
        raise ValueError("EPA causal acquisition has inadequate threshold negatives")
    threshold = float(np.quantile(negatives, 0.95, method="higher"))
    static_pair = max(pairs, key=lambda pair: _pair_fit_key(label, sentinels, pair))
    requests = sentinel_score > threshold
    accepted, denied = _accepted_requests(requests)
    if not accepted:
        raise ValueError("EPA causal acquisition fit has no accepted trigger lease")
    states = np.argmax(severity, axis=1)
    state_pairs: dict[int, tuple[int, int]] = {}
    support: dict[str, dict[str, object]] = {}
    for ordinal, sentinel in enumerate(sentinels):
        targets = np.asarray(
            [hour + 2 for hour in accepted if states[hour] == ordinal], dtype=np.int64
        )
        eligible = targets[onset_risk[targets]] if len(targets) else targets
        positives = int(np.sum(onset_truth[eligible])) if len(eligible) else 0
        negatives_count = len(eligible) - positives
        fallback = (
            len(eligible) < minimum_rows
            or positives < minimum_positives
            or negatives_count < minimum_negatives
        )
        selected = static_pair
        if not fallback:
            def key(pair: tuple[int, int]) -> tuple[float, float, int, int]:
                score = _continuous_score(label, sentinels + pair)
                mask = np.zeros(onset_risk.shape, dtype=np.bool_)
                mask[eligible] = True
                return (
                    average_precision(onset_truth, score, mask),
                    float(np.mean(score[mask & onset_truth])),
                    -pair[0],
                    -pair[1],
                )
            selected = max(pairs, key=key)
        state_pairs[sentinel] = selected
        support[str(sentinel)] = {
            "target_risk_rows": len(eligible),
            "onset_positives": positives,
            "onset_negatives": negatives_count,
            "fallback": fallback,
            "pair": list(selected),
        }
    nearest_pairs = {
        sentinel: _nearest_pair(trace, sentinel, non_sentinels)
        for sentinel in sentinels
    }
    eligible_request_hours = len(label.field_valid) - 2
    period = max(2, math.floor(eligible_request_hours / len(accepted) + 0.5))
    _, weekdays, hours = local_clock(trace, offset_hours)
    accepted_mask = np.zeros(len(label.field_valid), dtype=np.bool_)
    accepted_mask[list(accepted)] = True
    ranked: list[tuple[float, int, int, int]] = []
    eligible_mask = np.arange(len(label.field_valid)) < eligible_request_hours
    for weekday in range(7):
        for hour in range(24):
            cell = eligible_mask & (weekdays == weekday) & (hours == hour)
            count = int(cell.sum())
            hits = int(np.sum(cell & accepted_mask))
            ranked.append((-hits / max(count, 1), -hits, weekday, hour))
    keep = max(
        1,
        min(168, math.floor(168 * len(accepted) / eligible_request_hours + 0.5)),
    )
    compiled_cells = tuple((row[2], row[3]) for row in sorted(ranked)[:keep])
    payload = {
        "sentinels": sentinels,
        "threshold": threshold,
        "static_pair": static_pair,
        "state_pairs": state_pairs,
        "state_support": support,
        "nearest_pairs": nearest_pairs,
        "periodic_period": period,
        "compiled_cells": compiled_cells,
        "fit_requests": int(requests.sum()),
        "fit_accepted_leases": len(accepted),
        "fit_denied_leases": len(denied),
        "state_allocation_distinct": len(set(state_pairs.values())) > 1,
    }
    return {**payload, "sha256": _digest_json(payload)}


def _trigger_inputs(
    label: LabelData, sentinels: tuple[int, int], threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    severity = sentinel_severities(label, sentinels)
    requests = np.max(severity, axis=1) > threshold
    states = np.asarray(
        [sentinels[int(value)] for value in np.argmax(severity, axis=1)], dtype=np.int64
    )
    return severity, requests, states


def replay_policy(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    fit: Mapping[str, object],
    policy: str,
    offset_hours: int,
    *,
    sentinel_scores_override: np.ndarray | None = None,
    requests_override: np.ndarray | None = None,
    states_override: np.ndarray | None = None,
) -> dict[str, object]:
    if policy not in POLICIES:
        raise ValueError(f"unknown EPA causal acquisition policy: {policy}")
    steps, nodes = label.severity.shape
    if steps != 8760 or trace.values.shape != label.severity.shape:
        raise ValueError("EPA causal acquisition requires one 8760-hour field")
    sentinels = tuple(int(row) for row in fit["sentinels"])
    static_pair = tuple(int(row) for row in fit["static_pair"])
    non_sentinels = tuple(node for node in range(nodes) if node not in sentinels)
    public_pairs = _public_pairs(non_sentinels)
    months, weekdays, local_hours = local_clock(trace, offset_hours)
    severity, natural_requests, natural_states = _trigger_inputs(
        label, sentinels, float(fit["threshold"])
    )
    if sentinel_scores_override is not None:
        severity = np.asarray(sentinel_scores_override, dtype=np.float64)
        if severity.shape != (steps, 2):
            raise ValueError("EPA acquisition sentinel score override has wrong shape")
        natural_requests = np.max(severity, axis=1) > float(fit["threshold"])
        natural_states = np.asarray(
            [sentinels[int(value)] for value in np.argmax(severity, axis=1)],
            dtype=np.int64,
        )
    requests = np.zeros(steps, dtype=np.bool_)
    states = natural_states.copy()
    if policy in ADAPTIVE_CONTROL:
        requests = natural_requests.copy()
    elif policy == "public_periodic_static_responder_pair":
        requests[::int(fit["periodic_period"])] = True
    elif policy == "fit_weekhour_compiled_static_responder_pair":
        compiled = set(tuple(row) for row in fit["compiled_cells"])
        requests = np.asarray(
            [(int(day), int(hour)) in compiled for day, hour in zip(weekdays, local_hours)],
            dtype=np.bool_,
        )
    if requests_override is not None:
        requests = np.asarray(requests_override, dtype=np.bool_).copy()
        if requests.shape != (steps,):
            raise ValueError("EPA acquisition request override has wrong shape")
    if states_override is not None:
        states = np.asarray(states_override, dtype=np.int64).copy()
        if states.shape != (steps,):
            raise ValueError("EPA acquisition state override has wrong shape")
    reserved: dict[int, tuple[int, int]] = {}
    request_hours: list[int] = []
    accepted_hours: list[int] = []
    denied_hours: list[int] = []
    flex_pairs: list[tuple[int, int]] = []
    attempted = np.zeros((steps, nodes), dtype=np.bool_)
    request_policies = ADAPTIVE_CONTROL + (
        "public_periodic_static_responder_pair",
        "fit_weekhour_compiled_static_responder_pair",
    )
    for hour in range(steps):
        fallback = _public_pair(hour, public_pairs)
        selected = reserved.get(hour, fallback)
        if policy == "fit_static_responder_pair":
            selected = static_pair
        if policy == "all_node_sensing_ceiling":
            attempted[hour] = True
            selected = static_pair
        elif policy == "same_cut_privileged_responder_top2_ceiling":
            current = np.where(label.node_valid[hour], label.severity[hour], 0.0)
            selected = tuple(sorted(
                sorted(non_sentinels, key=lambda node: (-float(current[node]), node))[:2]
            ))
            attempted[hour, sentinels] = True
            attempted[hour, selected] = True
        else:
            attempted[hour, sentinels] = True
            attempted[hour, selected] = True
        flex_pairs.append(selected)
        if not requests[hour] or policy not in request_policies:
            continue
        request_hours.append(hour)
        if hour >= steps - 2 or hour + 1 in reserved or hour + 2 in reserved:
            denied_hours.append(hour)
            continue
        if policy == CANDIDATES[0]:
            chosen = tuple(int(row) for row in _mapping(fit["state_pairs"], "state pairs")[int(states[hour])])
        elif policy == CANDIDATES[1]:
            chosen = tuple(int(row) for row in _mapping(fit["nearest_pairs"], "nearest pairs")[int(states[hour])])
        else:
            chosen = static_pair
        reserved[hour + 1] = chosen
        reserved[hour + 2] = chosen
        accepted_hours.append(hour)
    if policy == "same_cut_privileged_responder_top2_ceiling":
        score = _second_largest(np.where(attempted & label.node_valid, label.severity, 0.0))
    else:
        score = _acquired_score(label, attempted)
    per_node = attempted.sum(axis=0).astype(np.int64)
    changes = sum(left != right for left, right in zip(flex_pairs, flex_pairs[1:]))
    dwell: list[int] = []
    for index, pair in enumerate(flex_pairs):
        if index == 0 or pair != flex_pairs[index - 1]:
            dwell.append(1)
        else:
            dwell[-1] += 1
    action_digest = hashlib.sha256()
    action_digest.update(policy.encode())
    action_digest.update(attempted.tobytes())
    action_digest.update(np.asarray(request_hours, dtype=np.int64).tobytes())
    action_digest.update(np.asarray(accepted_hours, dtype=np.int64).tobytes())
    adaptive = policy in ADAPTIVE_CONTROL
    work = {
        "attempted_senses": int(attempted.sum()),
        "successful_current_samples": int(np.sum(attempted & trace.observed)),
        "per_node_attempted_senses": per_node.tolist(),
        "score_status_reports": int(attempted.sum()),
        "trigger_or_schedule_requests": len(request_hours),
        "accepted_leases": len(accepted_hours),
        "denied_leases": len(denied_hours),
        "assignment_control_frames": len(accepted_hours) if adaptive else 0,
        "potential_responder_listener_hours": (nodes - 2) * steps if adaptive else 0,
        "flex_pair_changes": changes,
        "flex_pair_dwell_hours_mean": float(np.mean(dwell)),
        "flex_pair_dwell_hours_max": max(dwell),
        "attempt_concentration_hhi": float(np.sum((per_node / max(per_node.sum(), 1)) ** 2)),
    }
    return {
        "policy": policy,
        "attempted": attempted,
        "score": score,
        "months": months,
        "flex_pairs": tuple(flex_pairs),
        "request_hours": tuple(request_hours),
        "accepted_request_hours": tuple(accepted_hours),
        "denied_request_hours": tuple(denied_hours),
        "work": work,
        "action_sha256": action_digest.hexdigest(),
        "uses_same_cut_privileged_values": policy == CEILINGS[1],
        "admission_eligible": policy in BUDGETED,
    }


def mechanism_check(
    trace: EPAAQSFieldTrace,
    label: LabelData,
    fit: Mapping[str, object],
    policy: str,
    offset_hours: int,
) -> dict[str, object]:
    if policy not in CANDIDATES:
        raise ValueError("EPA acquisition mechanism check requires a candidate")
    baseline = replay_policy(trace, label, fit, policy, offset_hours)
    steps = len(label.field_valid)
    zero_requests = np.zeros(steps, dtype=np.bool_)
    default_states = np.full(steps, int(fit["sentinels"][0]), dtype=np.int64)
    no_request = replay_policy(
        trace, label, fit, policy, offset_hours,
        requests_override=zero_requests, states_override=default_states,
    )
    isolated: dict[str, object] | None = None
    state_pairs = (
        _mapping(fit["state_pairs"], "state pairs")
        if policy == CANDIDATES[0]
        else _mapping(fit["nearest_pairs"], "nearest pairs")
    )
    public_pairs = _public_pairs(
        tuple(node for node in range(label.severity.shape[1]) if node not in fit["sentinels"])
    )
    for hour in range(1, steps - 2):
        for state in fit["sentinels"]:
            chosen = tuple(state_pairs[int(state)])
            if chosen == _public_pair(hour + 1, public_pairs) and chosen == _public_pair(hour + 2, public_pairs):
                continue
            requests = zero_requests.copy()
            states = default_states.copy()
            requests[hour] = True
            states[hour] = int(state)
            changed = replay_policy(
                trace, label, fit, policy, offset_hours,
                requests_override=requests, states_override=states,
            )
            differences = [
                index for index, (left, right) in enumerate(zip(
                    no_request["flex_pairs"], changed["flex_pairs"]
                )) if left != right
            ]
            isolated = {
                "request_hour": hour,
                "state": int(state),
                "difference_hours": differences,
                "prefix_invariant_through_t": all(index > hour for index in differences),
                "only_tplus1_tplus2_changed": set(differences).issubset({hour + 1, hour + 2}),
                "action_changed": bool(differences),
            }
            if isolated["action_changed"]:
                break
        if isolated is not None and isolated["action_changed"]:
            break
    sentinel_scores = sentinel_severities(label, fit["sentinels"])
    threshold = float(fit["threshold"])
    baseline_accepted = set(baseline["accepted_request_hours"])
    score_intervention: dict[str, object] | None = None
    for future_hour in range(1, steps - 2):
        baseline_request = bool(np.max(sentinel_scores[future_hour]) > threshold)
        alternatives: list[np.ndarray] = []
        if baseline_request:
            alternatives.append(np.zeros(2, dtype=np.float64))
            for state in range(2):
                row = np.zeros(2, dtype=np.float64)
                row[state] = threshold + 10.0
                alternatives.append(row)
        else:
            for state in range(2):
                row = np.zeros(2, dtype=np.float64)
                row[state] = threshold + 10.0
                alternatives.append(row)
        for replacement in alternatives:
            altered_request = bool(np.max(replacement) > threshold)
            altered_state = int(fit["sentinels"][int(np.argmax(replacement))])
            if altered_request:
                target_pair = tuple(state_pairs[altered_state])
                could_change = any(
                    target_pair != baseline["flex_pairs"][future_hour + delta]
                    for delta in (1, 2)
                )
            else:
                could_change = future_hour in baseline_accepted and any(
                    _public_pair(future_hour + delta, public_pairs)
                    != baseline["flex_pairs"][future_hour + delta]
                    for delta in (1, 2)
                )
            if not could_change:
                continue
            altered_scores = sentinel_scores.copy()
            altered_scores[future_hour] = replacement
            changed = replay_policy(
                trace, label, fit, policy, offset_hours,
                sentinel_scores_override=altered_scores,
            )
            differences = tuple(
                index for index, (left, right) in enumerate(zip(
                    baseline["flex_pairs"], changed["flex_pairs"]
                )) if left != right
            )
            if not differences:
                continue
            changed_accepted = set(changed["accepted_request_hours"])
            changed_decisions = baseline_accepted ^ changed_accepted
            unexplained = tuple(
                hour for hour in differences
                if hour not in (future_hour + 1, future_hour + 2)
                and not ({hour - 1, hour - 2} & changed_decisions)
            )
            request_difference = set(baseline["request_hours"]) ^ set(changed["request_hours"])
            score_intervention = {
                "hour": future_hour,
                "baseline_score": sentinel_scores[future_hour].tolist(),
                "replacement_score": replacement.tolist(),
                "state_changed_at_t": (
                    altered_state
                    != int(fit["sentinels"][int(np.argmax(sentinel_scores[future_hour]))])
                ),
                "request_difference_hours": sorted(request_difference),
                "accepted_decision_difference_hours": sorted(changed_decisions),
                "action_difference_hours": list(differences),
                "prefix_invariant_through_t": all(hour > future_hour for hour in differences),
                "first_action_difference_hour": min(differences),
                "unexplained_downstream_action_hours": list(unexplained),
                "resolver_mediated": not unexplained,
                "action_changed": True,
            }
            break
        if score_intervention is not None:
            break
    non_sentinels = tuple(
        node for node in range(label.severity.shape[1]) if node not in fit["sentinels"]
    )
    changed_severity = label.severity.copy()
    changed_severity[:, non_sentinels] += 1000.0
    changed_severity.setflags(write=False)
    non_sentinel_label = replace(label, severity=changed_severity)
    non_sentinel = replay_policy(trace, non_sentinel_label, fit, policy, offset_hours)
    non_sentinel_independent = baseline["flex_pairs"] == non_sentinel["flex_pairs"]
    isolated_pass = bool(
        isolated
        and isolated["prefix_invariant_through_t"]
        and isolated["only_tplus1_tplus2_changed"]
        and isolated["action_changed"]
    )
    score_pass = bool(
        score_intervention
        and score_intervention["prefix_invariant_through_t"]
        and score_intervention["resolver_mediated"]
        and score_intervention["action_changed"]
    )
    result = {
        "policy": policy,
        "isolated_single_request": isolated,
        "sentinel_score_intervention": score_intervention,
        "future_score_prefix_invariant": bool(
            score_intervention and score_intervention["prefix_invariant_through_t"]
        ),
        "unsensed_non_sentinel_values_do_not_change_actions": non_sentinel_independent,
        "full_replay_first_possible_divergence_after_intervention": None
        if score_intervention is None else int(score_intervention["hour"]) + 1,
        "downstream_propagation_is_resolver_mediated": bool(
            score_intervention and score_intervention["resolver_mediated"]
        ),
        "observation_conditioned_action_difference": score_pass,
    }
    return {**result, "pass": isolated_pass and score_pass and non_sentinel_independent}


__all__ = [
    "ADAPTIVE_CONTROL", "BUDGETED", "CANDIDATES", "CEILINGS", "CONTROLS",
    "POLICIES", "_acquired_score", "fit_mapping", "local_clock", "mechanism_check",
    "replay_policy", "sentinel_severities",
]
