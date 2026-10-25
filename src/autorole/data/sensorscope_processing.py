"""Paid-history record-allocation controls; no source loading or physical-cost model."""
from __future__ import annotations

import numpy as np

CANDIDATES = ("greedy_cache_min2", "retain_colder_cyclic_probe", "optimistic_age_min2")


def _matrix(value):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] < 2 or np.isinf(result).any():
        raise ValueError("finite-or-missing time by node matrix required")
    return result


def _counts(value, shape):
    raw = np.asarray(value)
    if raw.shape != shape or not np.isfinite(raw).all() or (raw < 0).any() or (raw != np.floor(raw)).any():
        raise ValueError("nonnegative integer record counts required")
    return raw.astype(np.int64)


def fit_history(means, fit_bins):
    """Only the contiguous fit prefix can create initialization or volatility."""
    x = _matrix(means)
    if not isinstance(fit_bins, int) or not 0 < fit_bins < len(x):
        raise ValueError("fit prefix must leave a development period")
    fitted = x[:fit_bins]
    valid = np.isfinite(fitted)
    if not valid.any(axis=0).all():
        raise ValueError("each node requires an admissible fit observation")
    seen = np.array([np.flatnonzero(valid[:, j])[-1] for j in range(x.shape[1])], dtype=np.int64)
    last = fitted[seen, np.arange(x.shape[1])].copy()
    # Missing bins break consecutive differences; dropping them would bridge gaps.
    adjacent = valid[1:] & valid[:-1]
    differences = (fitted[1:] - fitted[:-1])[adjacent]
    sigma = float(np.sqrt(np.mean(differences ** 2))) if differences.size else 0.0
    return {"shared_sigma": sigma, "sigma_fit_differences": int(differences.size),
            "fit_node_means": np.nanmean(fitted, axis=0), "last_paid_values": last,
            "last_seen_bin": seen, "fit_bins": fit_bins}


def _lowest_two(scores, ids):
    chosen = np.lexsort((ids, scores))[:2]
    return chosen[np.argsort(ids[chosen])]


def _readout(values):
    valid = values[np.isfinite(values)]
    return float(valid.min()) if valid.size else np.nan


def _compiled_choose(state, ids):
    """Generic tuple state holds an owner ID and a position in public ID order."""
    owner_id, position = state
    order = np.argsort(ids)
    while int(ids[order[position]]) == owner_id:
        position = (position + 1) % len(ids)
    partner = int(order[position])
    owner = int(np.flatnonzero(ids == owner_id)[0])
    chosen = np.array(sorted((owner, partner), key=lambda i: int(ids[i])), dtype=np.int64)
    return chosen, (owner_id, (position + 1) % len(ids))


def _compiled_observe(state, chosen, selector_values, ids):
    options = [(float(value), int(ids[index])) for index, value in zip(chosen, selector_values, strict=True) if np.isfinite(value)]
    return (min(options)[1], state[1]) if options else state


def replay_policy(name, means, raw_counts, station_ids, fit_bins, fit,
                  redact_selector_values=False, compiled=False):
    """Return DEV-only traces. Selection precedes every current-row query.

    The selector receives cached paid values, age, and public time/IDs. Current
    missingness and the all-node evaluator mask are never selector inputs. A cut
    redacts only future selector updates; its current readout remains unchanged.
    """
    x = _matrix(means)
    raw = _counts(raw_counts, x.shape)
    ids = np.asarray(station_ids, dtype=np.int64)
    if ids.shape != (x.shape[1],) or len(set(ids.tolist())) != len(ids) or (ids < 0).any():
        raise ValueError("unique numeric station IDs required")
    if name not in (*CANDIDATES, "cyclic_pair") or (compiled and name != "retain_colder_cyclic_probe"):
        raise ValueError("unknown or unsupported compiled policy")
    if fit.get("fit_bins") != fit_bins or not 0 < fit_bins < len(x):
        raise ValueError("fit/development boundary mismatch")
    cache = np.array(fit["last_paid_values"], dtype=np.float64, copy=True)
    seen = np.array(fit["last_seen_bin"], dtype=np.int64, copy=True)
    fitted_means = np.asarray(fit["fit_node_means"], dtype=np.float64)
    if any(a.shape != ids.shape for a in (cache, seen, fitted_means)) or not np.isfinite(cache).all() or not np.isfinite(fitted_means).all():
        raise ValueError("invalid common fit state")
    sigma = float(fit["shared_sigma"])
    if not np.isfinite(sigma) or sigma < 0 or (seen < 0).any() or (seen >= fit_bins).any():
        raise ValueError("invalid paid history age or volatility")
    owner = int(np.lexsort((ids, cache))[0])
    cursor = 0
    compiled_state = (int(ids[owner]), 0)
    order = np.argsort(ids)
    actions, predictions, observations, selector_observations = [], [], [], []
    cache_before, age_before, record_events = [], [], []
    previous = set()
    switches = 0
    for step, time in enumerate(range(fit_bins, len(x))):
        age = time - seen
        cache_before.append(cache.copy()); age_before.append(age.copy())
        # No current x/raw row is accessed until a pair is fixed.
        if name == "greedy_cache_min2":
            chosen = _lowest_two(cache, ids)
        elif name == "optimistic_age_min2":
            chosen = _lowest_two(cache - sigma * np.sqrt(age), ids)
        elif name == "cyclic_pair":
            chosen = order[[step % len(ids), (step + 1) % len(ids)]]
            chosen = chosen[np.argsort(ids[chosen])]
        elif compiled:
            chosen, compiled_state = _compiled_choose(compiled_state, ids)
        else:
            while int(order[cursor]) == owner:
                cursor = (cursor + 1) % len(ids)
            partner = int(order[cursor])
            chosen = np.array(sorted((owner, partner), key=lambda i: int(ids[i])), dtype=np.int64)
            cursor = (cursor + 1) % len(ids)
        selected = x[time, chosen].copy()
        visible_to_selector = selected.copy()
        good = np.isfinite(selected)
        if redact_selector_values:
            visible_to_selector[good] = fitted_means[chosen[good]]
        predictions.append(_readout(selected))
        observations.append(selected); selector_observations.append(visible_to_selector)
        actions.append(ids[chosen].copy())
        record_events.append(int(raw[time, chosen].sum()))
        membership = set(map(int, ids[chosen]))
        switches += len(membership.symmetric_difference(previous)); previous = membership
        # Only paid selected reports can update the next selection state.
        cache[chosen[good]] = visible_to_selector[good]
        seen[chosen[good]] = time
        if name == "retain_colder_cyclic_probe":
            if compiled:
                compiled_state = _compiled_observe(compiled_state, chosen, visible_to_selector, ids)
            elif good.any():
                owner = min((int(i) for i, ok in zip(chosen, good, strict=True) if ok),
                            key=lambda i: (float(cache[i]), int(ids[i])))
    length = len(x) - fit_bins
    return {"actions": np.asarray(actions, dtype=np.int64), "predictions": np.asarray(predictions),
            "selected_values": np.asarray(observations), "selector_values": np.asarray(selector_observations),
            "cache_before": np.asarray(cache_before), "age_before": np.asarray(age_before),
            "record_events_per_bin": np.asarray(record_events, dtype=np.int64),
            "costs": {"executed_bins": length, "query_events": 2 * length, "report_events": 2 * length,
                      "raw_record_processing_events": int(sum(record_events)), "membership_changes": switches}}


def static_trace(means, raw_counts, station_ids, indices):
    """Fixed singleton/pair/full-reference readouts, with every bin charged."""
    x = _matrix(means)
    raw = _counts(raw_counts, x.shape)
    ids = np.asarray(station_ids, dtype=np.int64)
    selected = np.asarray(indices, dtype=np.int64)
    if selected.ndim != 1 or not len(selected) or len(set(selected.tolist())) != len(selected) or (selected < 0).any() or (selected >= x.shape[1]).any():
        raise ValueError("invalid fixed subset")
    values = x[:, selected]
    predictions = np.min(np.where(np.isfinite(values), values, np.inf), axis=1)
    predictions[~np.isfinite(predictions)] = np.nan
    events = raw[:, selected].sum(axis=1)
    return {"predictions": predictions, "station_ids": ids[selected].tolist(), "record_events_per_bin": events,
            "costs": {"executed_bins": len(x), "query_events": len(x) * len(selected),
                      "report_events": len(x) * len(selected), "raw_record_processing_events": int(events.sum()),
                      "membership_changes": len(selected)}}


def metrics(predictions, truth, mask):
    predictions = np.asarray(predictions, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if predictions.shape != truth.shape or predictions.shape != mask.shape or predictions.ndim != 1:
        raise ValueError("shared one-dimensional scoring arrays required")
    if not mask.any():
        return {"mean_missed_minimum_celsius": None, "p95_missed_minimum_celsius": None, "scored_bins": 0}
    if not np.isfinite(predictions[mask]).all() or not np.isfinite(truth[mask]).all():
        raise ValueError("scored prediction/target must be finite")
    loss = predictions[mask] - truth[mask]
    if (loss < -1e-12).any():
        raise ValueError("selected current minimum cannot undercut the full current minimum")
    loss = np.maximum(loss, 0)
    return {"mean_missed_minimum_celsius": float(loss.mean()),
            "p95_missed_minimum_celsius": float(np.quantile(loss, .95, method="linear")),
            "scored_bins": int(mask.sum())}


def pareto_dominates(control, candidate, tolerance=1e-12):
    """Only measured quality and logical event counts enter this partial order."""
    quality = ("mean_missed_minimum_celsius", "p95_missed_minimum_celsius")
    costs = ("raw_record_processing_events", "query_events", "report_events", "membership_changes")
    a = [control["metrics"][key] for key in quality]
    b = [candidate["metrics"][key] for key in quality]
    if any(value is None for value in (*a, *b)):
        return False
    weak = all(x <= y + tolerance for x, y in zip(a, b, strict=True))
    weak &= all(control["costs"][key] <= candidate["costs"][key] for key in costs)
    strict = any(x < y - tolerance for x, y in zip(a, b, strict=True))
    strict |= any(control["costs"][key] < candidate["costs"][key] for key in costs)
    return bool(weak and strict)


def screen_gate(candidate, reference, own_cut, value_blind_controls,
                improvement_fraction=.10, tolerance=1e-12):
    """A development opportunity gate; no role, neural or physical-cost claim."""
    key = "mean_missed_minimum_celsius"
    current, baseline, cut = (item["metrics"][key] for item in (candidate, reference, own_cut))
    if any(value is None for value in (current, baseline, cut)):
        return {"passes": False, "reason": "no_scored_windows", "checks": {}}
    dominators = [item["name"] for item in value_blind_controls if pareto_dominates(item, candidate, tolerance)]
    checks = {
        "positive_static_loss": baseline > 0,
        "strict_mean_gain": current < baseline - tolerance,
        "relative_gain": current <= (1 - improvement_fraction) * baseline + tolerance,
        "no_tail_increase": candidate["metrics"]["p95_missed_minimum_celsius"] <= reference["metrics"]["p95_missed_minimum_celsius"] + tolerance,
        "no_more_record_work_than_reference": candidate["costs"]["raw_record_processing_events"] <= reference["costs"]["raw_record_processing_events"],
        "strict_selector_value_gain": current < cut - tolerance,
        "no_more_record_work_than_cut": candidate["costs"]["raw_record_processing_events"] <= own_cut["costs"]["raw_record_processing_events"],
        "not_dominated_by_value_blind_control": not dominators,
    }
    return {"passes": bool(all(checks.values())), "checks": checks, "dominating_controls": dominators,
            "mean_improvement_fraction": (baseline - current) / baseline if baseline > 0 else None}
