"""Cold paid-history continuous controls and fit/calibration-only static selection."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from autorole.data.epa_aqs_pm25_action_value import InsufficientChronologicalSupport
from autorole.data.epa_aqs_pm25_paid_history import PaidWindow, _integer
from autorole.data.epa_aqs_pm25_partial_history import _schedule_window, fit_alarm_threshold, rolling_truth
from autorole.data.epa_aqs_pm25_partial_history_metrics import episode_table
from autorole.data.epa_aqs_pm25_prequential import _point_run
from autorole.data.epa_aqs_pm25_window_gaussian import posterior_window, select_information


POLICIES = ("fit_static", "public_periodic", "variance", "threshold_brier")


def _models(model, full_weight):
    if isinstance(full_weight, (bool, np.bool_)):
        raise ValueError("invalid continuous mixture weight")
    alpha = float(full_weight)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1 or model.window != 24:
        raise ValueError("invalid continuous model or mixture weight")
    return (model, replace(model, spatial_covariance=np.diag(np.diag(model.spatial_covariance)))), alpha


def _validate_splits(left, right, model):
    identities = []
    for trace in (left, right):
        values, observed = np.asarray(trace.values), np.asarray(trace.observed)
        stamps, ids = tuple(trace.timestamps_gmt), tuple(trace.node_ids)
        if (np.iscomplexobj(values) or values.ndim != 2 or values.shape != observed.shape
                or values.shape != (len(stamps), len(ids)) or len(ids) != len(model.mean)
                or len(ids) < 2 or len(set(ids)) != len(ids) or not stamps
                or observed.dtype != np.bool_ or np.isinf(values).any()
                or not np.array_equal(np.isfinite(values), observed)
                or any(b - a != timedelta(hours=1) for a, b in zip(stamps, stamps[1:]))):
            raise ValueError("invalid split trace identity, shape, availability or hourly clock")
        identities.append(ids)
    if identities[0] != identities[1] or right.timestamps_gmt[0] <= left.timestamps_gmt[-1]:
        raise ValueError("split node identity or chronology changed")
    left_coords = getattr(left, "coordinates_lat_lon", None)
    right_coords = getattr(right, "coordinates_lat_lon", None)
    if ((left_coords is None) != (right_coords is None)
            or (left_coords is not None and
                (np.asarray(left_coords).shape != (len(identities[0]), 2)
                 or not np.array_equal(left_coords, right_coords)))):
        raise ValueError("split coordinates changed")
    return identities[0]


def _mean(view, models, alpha):
    nodes = len(models[0].mean)
    full, diag = (posterior_window(model, view).mean[:nodes] for model in models)
    return alpha * full + (1. - alpha) * diag


def continuous_replay(raw, model, *, budget, full_weight, policy, static_nodes=None):
    """Decide before acquisition; failed selected attempts advance the cold window."""
    if np.iscomplexobj(raw):
        raise ValueError("continuous values must be real")
    raw = np.asarray(raw, dtype=float)
    nodes = len(model.mean)
    budget = _integer(budget, "budget", minimum=1)
    if raw.ndim != 2 or not len(raw) or raw.shape[1] != nodes or nodes < 2 or np.isinf(raw).any():
        raise ValueError("invalid continuous values")
    if policy not in POLICIES or (policy == "fit_static") != (static_nodes is not None):
        raise ValueError("invalid continuous policy or static subset")
    models, alpha = _models(model, full_weight)
    history = PaidWindow(nodes=nodes, budget=budget, window=24)
    if static_nodes is not None:
        static_nodes = history.checked_nodes(static_nodes)
    attempted = np.zeros(raw.shape, dtype=bool)
    acquired = np.full(raw.shape, np.nan)
    means = np.empty(raw.shape)
    for hour in range(len(raw)):
        if policy == "fit_static":
            selected = static_nodes
        elif policy == "public_periodic":
            selected = tuple((budget * hour + j) % nodes for j in range(budget))
        else:
            prior = posterior_window(model, history.view(), before_next=True)
            selected = select_information(model, prior, budget=budget, objective=policy)
        observed = raw[hour, list(selected)]
        history.advance(hour, selected, observed)
        attempted[hour, list(selected)] = True
        acquired[hour, list(selected)] = observed
        means[hour] = _mean(history.view(), models, alpha)
    return _point_run(attempted, acquired, means)


def _grid_truth(trace, count):
    count = _integer(count, "count", minimum=1)
    length = len(trace.values)
    if length < 24 + count:
        raise ValueError("static endpoint grid needs distinct post-warmup endpoints")
    grid = np.floor(np.linspace(24, length - 1, count)).astype(int)
    truth = rolling_truth(trace)
    event, valid = truth.field_event[grid], truth.field_valid[grid]
    support = {"positive": int(np.sum(event & valid)), "negative": int(np.sum(~event & valid))}
    if support["positive"] < 2 or support["negative"] < 100:
        raise InsufficientChronologicalSupport("static grid lacks positive or negative support",
                                               support={"grid": grid.tolist(), **support})
    return grid, event, valid, support


def _endpoint_scores(raw, grid, models, alpha, subset):
    scores = []
    for endpoint in grid:
        view = _schedule_window(raw, int(endpoint), budget=len(subset), static_nodes=subset)
        mean = _mean(view, models, alpha)
        scores.append(float(np.partition(mean, len(mean) - 2)[-2]))
    return np.asarray(scores)


def select_static(fit, calibration, model, *, budget, full_weight, count=256):
    """All canonical subsets on fixed grids, with split-specific calibration."""
    models, alpha = _models(model, full_weight)
    budget = _integer(budget, "budget", minimum=1)
    nodes = len(model.mean)
    if budget > nodes or nodes < 2:
        raise ValueError("invalid static selection budget")
    node_ids = _validate_splits(fit, calibration, model)
    grids = [_grid_truth(trace, count) for trace in (fit, calibration)]
    rows = []
    for subset in combinations(range(nodes), budget):
        scores = [_endpoint_scores(trace.values, grid[0], models, alpha, subset)
                  for trace, grid in zip((fit, calibration), grids)]
        thresholds = [fit_alarm_threshold(score, grid[1], grid[2], score_kind="ranking")
                      for score, grid in zip(scores, grids)]
        counts = []
        for score, (_, event, valid, _), threshold in zip(scores, grids, thresholds):
            alarm = score >= threshold
            counts.append((int(np.sum(valid & event & ~alarm)), int(np.sum(valid & ~event & alarm))))
        rows.append({"subset": list(subset), "fit_threshold": thresholds[0],
                     "validation_threshold": thresholds[1],
                     "fit_fn": counts[0][0], "fit_fp": counts[0][1],
                     "validation_fn": counts[1][0], "validation_fp": counts[1][1],
                     "fit_scores": scores[0].tolist(), "validation_scores": scores[1].tolist()})
    best = min(rows, key=lambda row: (row["validation_fn"], row["validation_fp"],
                                      row["fit_fn"], row["fit_fp"], row["subset"]))
    coordinates = getattr(fit, "coordinates_lat_lon", None)
    return {"selected_subset": best["subset"], "node_ids": list(node_ids),
            "coordinates_lat_lon": None if coordinates is None else np.asarray(coordinates).tolist(),
            "candidates": rows,
            "fit_grid": grids[0][0].tolist(), "validation_grid": grids[1][0].tolist(),
            "fit_event": grids[0][1].tolist(), "fit_valid": grids[0][2].tolist(),
            "validation_event": grids[1][1].tolist(), "validation_valid": grids[1][2].tolist(),
            "fit_support": grids[0][3], "validation_support": grids[1][3],
            "scope": "joint_validation_selection_and_calibration_optimistic_development_fixed_grids_not_full_optimality"}


def preprobe_tied_subsets(selection):
    """Validate the complete fixed-grid selection record and return every best tie."""
    ids = selection["node_ids"]
    selected = selection["selected_subset"]
    nodes, budget = len(ids), len(selected)
    if nodes < 2 or len(set(ids)) != nodes or not 1 <= budget <= nodes:
        raise ValueError("invalid selection identities or budget")
    canonical = list(combinations(range(nodes), budget))
    by_subset = {}
    for row in selection["candidates"]:
        subset = tuple(row["subset"])
        if subset not in canonical or subset in by_subset:
            raise ValueError("incomplete or duplicate canonical subset table")
        by_subset[subset] = row
    if set(by_subset) != set(canonical) or tuple(selected) not in by_subset:
        raise ValueError("incomplete canonical subset table or selected subset")
    grids = []
    for phase in ("fit", "validation"):
        grid, event, valid = (selection[phase + key] for key in ("_grid", "_event", "_valid"))
        if (not isinstance(grid, list) or not grid or len(event) != len(grid) or len(valid) != len(grid)
                or any(type(x) is not int for x in grid) or grid[0] != 24
                or grid != np.floor(np.linspace(24, grid[-1], len(grid))).astype(int).tolist()
                or len(set(grid)) != len(grid)
                or any(type(x) is not bool for x in event + valid)):
            raise ValueError("invalid fixed selection grid or truth")
        event, valid = np.asarray(event, dtype=bool), np.asarray(valid, dtype=bool)
        positive, negative = int(np.sum(event & valid)), int(np.sum(~event & valid))
        if (positive < 2 or negative < 100 or selection[phase + "_support"] !=
                {"positive": positive, "negative": negative}):
            raise ValueError("selection support changed")
        grids.append((phase, len(grid), event, valid))
    for row in by_subset.values():
        for phase, length, event, valid in grids:
            scores = np.asarray(row[phase + "_scores"], dtype=float)
            if scores.shape != (length,) or not np.isfinite(scores).all():
                raise ValueError("invalid selection scores")
            threshold = fit_alarm_threshold(scores, event, valid, score_kind="ranking")
            alarm = scores >= threshold
            fn = int(np.sum(valid & event & ~alarm))
            fp = int(np.sum(valid & ~event & alarm))
            if (row[phase + "_threshold"] != threshold or row[phase + "_fn"] != fn
                    or row[phase + "_fp"] != fp):
                raise ValueError("selection threshold or rank counts changed")
    def rank(row):
        return (row["validation_fn"], row["validation_fp"], row["fit_fn"], row["fit_fp"])
    best = min(rank(row) for row in by_subset.values())
    tied = [subset for subset in canonical if rank(by_subset[subset]) == best]
    if tuple(selected) != tied[0]:
        raise ValueError("selected subset does not match frozen tie-break")
    return [list(subset) for subset in tied]


def _truth(trace):
    truth = rolling_truth(trace)
    valid = np.asarray(truth.field_valid, dtype=bool).copy()
    valid[:24] = False
    event = np.asarray(truth.field_event, dtype=bool) & valid
    return truth, valid, event


def _calibration_support(valid, event):
    support = {"positive": int(np.sum(valid & event)), "negative": int(np.sum(valid & ~event))}
    if support["positive"] < 2 or support["negative"] < 100:
        raise InsufficientChronologicalSupport(
            "continuous calibration lacks positive or negative support", support=support)


def evaluate_static(calibration, probe, model, *, budget, full_weight, subset, offset=0):
    """Evaluate one predetermined subset as independent continuous cold splits."""
    _validate_splits(calibration, probe, model)
    offset = timedelta(hours=offset)
    rows, threshold = {}, None
    for phase, trace in (("calibration", calibration), ("probe", probe)):
        truth, valid, event = _truth(trace)
        run = continuous_replay(trace.values, model, budget=budget, full_weight=full_weight,
                                policy="fit_static", static_nodes=subset)
        if phase == "calibration":
            _calibration_support(valid, event)
            threshold = fit_alarm_threshold(run.field_scores, event, valid, score_kind="ranking")
        rows[phase] = _row(trace, truth, valid, event, run, threshold, offset)
    return {"subset": list(subset), **rows}


def _row(trace, truth, valid, event, run, threshold, offset):
    alarm = run.field_scores >= threshold
    node_valid = np.asarray(truth.node_valid, dtype=bool).copy()
    node_valid[:24] = False
    error = (run.means - np.asarray(truth.severity) * 15.) ** 2
    def mse(mask):
        return float(error[mask].mean()) if mask.any() else None
    months = [(stamp + offset).strftime("%Y-%m") for stamp in trace.timestamps_gmt]
    episodes = episode_table(SimpleNamespace(field_event=event, field_valid=valid), alarm, months)
    eligible = [r for r in episodes["rows"] if r["known_onset"]
                and (not r["right_censored"] or r["observed_duration_hours"] >= 7)]
    early = [r for r in episodes["rows"] if r["known_onset"] and r["right_censored"]
             and r["observed_duration_hours"] < 7 and r["detected_by"]["6"]]
    changes = np.any(run.attempted[1:] != run.attempted[:-1], axis=1)
    boundaries = np.r_[0, np.flatnonzero(changes) + 1, len(valid)]
    bits = np.sum(run.attempted.astype(np.int64) * (1 << np.arange(run.attempted.shape[1])), axis=1)
    return {"threshold": float(threshold), "scores": run.field_scores.tolist(), "means": run.means.tolist(),
            "acquired": np.where(np.isfinite(run.acquired), run.acquired, None).tolist(),
            "attempted_node_bitmasks": bits.tolist(), "attempts": int(run.attempted.sum()),
            "successes": int(np.isfinite(run.acquired).sum()),
            "fn": int(np.sum(valid & event & ~alarm)), "fp": int(np.sum(valid & ~event & alarm)),
            "positive_valid": int(np.sum(valid & event)), "negative_valid": int(np.sum(valid & ~event)),
            "invalid": int((~valid).sum()), "mse": mse(node_valid),
            "unselected_mse": mse(node_valid & ~run.attempted), "action_changes": int(changes.sum()),
            "dwell_hours": np.diff(boundaries).tolist(), "episodes": episodes,
            "evaluable_onsets": len(eligible),
            "evaluable_detected_within6h": sum(r["detected_by"]["6"] for r in eligible),
            "censored_short_early_hits": len(early)}


def _paired_ci(candidate, control, event, valid, *, positive=False):
    mask = valid & (event if positive else ~event)
    blocks = [np.arange(i, min(i + 48, len(mask))) for i in range(0, len(mask), 48)]
    totals = np.array([mask[b].sum() for b in blocks])
    if positive and np.count_nonzero(totals) < 5:
        return {"status": "unsupported_fewer_than_5_positive_blocks", "interval": None}
    if not totals.sum():
        return {"status": "unsupported_no_valid_hours", "interval": None}
    a = np.asarray(candidate["scores"]) >= candidate["threshold"]
    b = np.asarray(control["scores"]) >= control["threshold"]
    differences = ((~a).astype(int) - (~b).astype(int) if positive else a.astype(int) - b.astype(int))
    sums = np.array([differences[block][mask[block]].sum() for block in blocks])
    rng = np.random.default_rng(2026101903)
    sampled = rng.integers(0, len(blocks), size=(1000, len(blocks)))
    denominator = totals[sampled].sum(axis=1)
    draws = sums[sampled].sum(axis=1)
    values = draws[denominator > 0] / denominator[denominator > 0]
    return {"status": "complete", "interval": np.quantile(values, [.025, .975]).tolist(),
            "block_hours": 48, "draws": 1000, "seed": 2026101903}


def evaluate_continuous(calibration, probe, model, *, budget, full_weight, selection, offset=0):
    """Independent cold phases; all thresholds use calibration, never probe."""
    node_ids = _validate_splits(calibration, probe, model)
    if selection.get("node_ids") != list(node_ids):
        raise ValueError("static selection node identity changed")
    coordinates = getattr(calibration, "coordinates_lat_lon", None)
    if selection.get("coordinates_lat_lon") != (None if coordinates is None else np.asarray(coordinates).tolist()):
        raise ValueError("static selection coordinates changed")
    offset = timedelta(hours=offset)
    subset = tuple(selection["selected_subset"])
    phases = {}
    probe_truth = None
    for phase, trace in (("calibration", calibration), ("probe", probe)):
        truth, valid, event = _truth(trace)
        if phase == "calibration":
            _calibration_support(valid, event)
        phases[phase] = {}
        for policy in POLICIES:
            run = continuous_replay(trace.values, model, budget=budget, full_weight=full_weight,
                                    policy=policy, static_nodes=subset if policy == "fit_static" else None)
            if phase == "calibration":
                threshold = fit_alarm_threshold(run.field_scores, event, valid, score_kind="ranking")
            else:
                threshold = phases["calibration"][policy]["threshold"]
            phases[phase][policy] = _row(trace, truth, valid, event, run, threshold, offset)
        if phase == "probe":
            probe_truth = (event, valid)
    rows = phases["probe"]
    contrasts = []
    for policy in ("variance", "threshold_brier"):
        candidate = rows[policy]
        wins = []
        for control in ("public_periodic", "fit_static"):
            base = rows[control]
            if candidate["evaluable_onsets"] != base["evaluable_onsets"]:
                raise ValueError("episode denominator differs between policies")
            strict = (candidate["fn"] <= base["fn"] and candidate["fp"] <= base["fp"]
                      and (candidate["fn"] < base["fn"] or candidate["fp"] < base["fp"]))
            wins.append(strict and candidate["evaluable_detected_within6h"] >= base["evaluable_detected_within6h"])
            contrasts.append({"candidate": policy, "control": control, "strict_pareto": strict,
                "fp_rate_difference_ci": _paired_ci(candidate, base, *probe_truth),
                "fn_rate_difference_ci": _paired_ci(candidate, base, *probe_truth, positive=True)})
        candidate["beats_both_controls"] = bool(all(wins) and candidate["evaluable_onsets"] >= 2)
    return {**phases, "contrasts": contrasts, "selection": {"selected_subset": list(subset)},
            "decision": ("INCONCLUSIVE_INSUFFICIENT_EVALUABLE_ONSETS"
                         if rows["public_periodic"]["evaluable_onsets"] < 2 else
                         "DYNAMIC_BEATS_BOTH" if any(rows[p]["beats_both_controls"]
                                                     for p in ("variance", "threshold_brier")) else "NO_DYNAMIC_GAIN")}
