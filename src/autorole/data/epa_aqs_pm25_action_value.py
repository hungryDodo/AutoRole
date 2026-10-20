"""Bounded causal-global candidate proposals and hindsight evaluation.

This is not a general action-space ceiling or a deployable role/allocation
policy: causal-global candidates see only a copied paid history, whereas the
environment below opens a supplied future tape after an action is frozen.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import timedelta
from itertools import combinations
from math import comb
import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import PaidView, _integer, _readonly
from autorole.data.epa_aqs_pm25_partial_history import _schedule_window, rolling_truth
from autorole.data.epa_aqs_pm25_partial_history import fit_alarm_threshold
from autorole.data.epa_aqs_pm25_prequential import fit_static_weight, mix_replay, replay_pair
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, condition_current, fit_window_model, posterior_window, select_information,
)


ARMS = ("public_periodic", "variance", "threshold_brier")
DWELL_ARM = "compiled_periodic_hold"


class InsufficientChronologicalSupport(ValueError):
    """A prespecified data-support failure, not a numerical/programming failure."""

    def __init__(self, reason: str, *, support: dict[str, object]):
        super().__init__(reason)
        self.support = support


def chronological_blocks(trace):
    """Fixed first-half fit, third-quarter calibration, and final-quarter probe cuts."""
    length = len(trace.timestamps_gmt)
    if (length < 4 or trace.values.ndim != 2 or trace.values.shape[0] != length
            or trace.observed.shape != trace.values.shape or trace.qualifiers.shape != trace.values.shape
            or any(right - left != timedelta(hours=1)
                   for left, right in zip(trace.timestamps_gmt, trace.timestamps_gmt[1:]))):
        raise ValueError("chronological control needs at least four consecutive hourly rows")
    cuts = (0, length // 2, 3 * length // 4, length)
    if any(right <= left for left, right in zip(cuts, cuts[1:])):
        raise ValueError("chronological control has an empty fixed block")
    def block(left: int, right: int):
        return replace(trace,
                       timestamps_gmt=tuple(trace.timestamps_gmt[left:right]),
                       values=_readonly(trace.values[left:right]),
                       observed=_readonly(trace.observed[left:right]),
                       qualifiers=_readonly(trace.qualifiers[left:right]))
    return block(*cuts[:2]), block(*cuts[1:3]), block(*cuts[2:]), cuts


def _json_model(model: GaussianWindowModel) -> dict[str, object]:
    result = asdict(model)
    for key, value in tuple(result.items()):
        if isinstance(value, np.ndarray):
            result[key] = value.tolist()
    return result


def fit_chronological_control(trace, *, budget: int) -> tuple[dict[str, object], object]:
    """Fit/threshold without probe access, returning a cold final-quarter trace."""
    fit, calibration, probe, cuts = chronological_blocks(trace)
    nodes = fit.values.shape[1]
    budget = _integer(budget, "budget", minimum=1)
    if nodes < 2 or budget > nodes:
        raise ValueError("chronological control needs a valid budget and at least two nodes")
    known = np.isfinite(_real_matrix(fit.values, "chronological fit values"))
    support = {
        "raw_cut_indices": list(cuts), "fit_observations_per_node": known.sum(axis=0).tolist(),
        "fit_min_pair_common_hours": int((known.astype(int).T @ known.astype(int)).min()),
        "fit_consecutive_pairs_per_node": (known[:-1] & known[1:]).sum(axis=0).tolist(),
    }
    if (np.any(known.sum(axis=0) < 48) or support["fit_min_pair_common_hours"] < 24
            or np.any((known[:-1] & known[1:]).sum(axis=0) < 24)):
        raise InsufficientChronologicalSupport("chronological model lacks frozen fit support", support=support)
    model = fit_window_model(fit.values)
    fit_pair = replay_pair(fit.values, model, budget=budget)
    fit_truth = rolling_truth(fit)
    target = np.asarray(fit_truth.severity, dtype=float) * 15.
    node_valid = np.asarray(fit_truth.node_valid, dtype=bool).copy()
    node_valid[:24] = False
    support["fit_node_cells_after_warmup"] = int(node_valid.sum())
    if not node_valid.any():
        raise InsufficientChronologicalSupport("chronological mixture has no valid targets", support=support)
    alpha = fit_static_weight(fit_pair, target, node_valid)

    calibration_pair = replay_pair(calibration.values, model, budget=budget)
    calibration_run = mix_replay(calibration_pair, alpha)
    calibration_truth = rolling_truth(calibration)
    valid = np.asarray(calibration_truth.field_valid, dtype=bool).copy()
    valid[:24] = False
    event = np.asarray(calibration_truth.field_event, dtype=bool)
    positives, negatives = int(np.sum(valid & event)), int(np.sum(valid & ~event))
    support.update(calibration_positive_hours=positives, calibration_negative_hours=negatives)
    if positives < 2 or negatives < 100:
        raise InsufficientChronologicalSupport(
            "chronological calibration lacks two positives or 100 negatives after warmup", support=support)
    threshold = fit_alarm_threshold(calibration_run.field_scores, event, valid, score_kind="ranking")
    support["calibration_false_alarm_hours"] = int(np.sum(
        valid & ~event & (np.asarray(calibration_run.field_scores) >= threshold)))
    plan = {
        "model": _json_model(model), "full_weight": alpha, "threshold": threshold,
        "fit_hours": len(fit.timestamps_gmt), "calibration_hours": len(calibration.timestamps_gmt),
        "probe_hours": len(probe.timestamps_gmt), "raw_cut_indices": list(cuts),
        "valid_class_support": support,
        "flags": {"warmup_hours": 24, "cold_probe": True},
    }
    return plan, probe


def _real_matrix(value: object, name: str, *, nodes: int | None = None) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric") from error
    if (result.ndim != 2 or result.shape[0] == 0 or not result.shape[1]
            or (nodes is not None and result.shape[1] != nodes) or np.isinf(result).any()):
        raise ValueError(f"{name} must be a finite-or-NaN hour-by-node matrix")
    return result


def _weight(value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("full_weight must be in [0, 1]")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("full_weight must be in [0, 1]") from error
    if not np.isfinite(result) or not 0. <= result <= 1.:
        raise ValueError("full_weight must be in [0, 1]")
    return result


def _checked_selection(selected: object, *, nodes: int, budget: int) -> tuple[int, ...]:
    try:
        answer = tuple(_integer(node, "selected node") for node in selected)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError("selection must contain exactly K distinct in-range nodes") from error
    if len(answer) != budget or len(set(answer)) != budget or max(answer, default=nodes) >= nodes:
        raise ValueError("selection must contain exactly K distinct in-range nodes")
    return answer


def decision_grid(length: int, *, count: int = 48, window: int = 24) -> np.ndarray:
    """Strictly distinct decision hours, each with 24 prior and future hours."""
    length, count, window = (_integer(length, "length", minimum=1),
                             _integer(count, "count", minimum=1),
                             _integer(window, "window", minimum=1))
    if length < 2 * window or length - 2 * window + 1 < count:
        raise ValueError("trace cannot supply distinct complete branch decisions")
    grid = np.floor(np.linspace(window, length - window, count)).astype(int)
    if len(np.unique(grid)) != count or np.any(np.diff(grid) < window):
        raise ValueError("decision grid must be distinct nonoverlapping windows")
    return _readonly(grid)


def paid_features(view: PaidView) -> dict[str, object]:
    """JSON-safe paid-history features; never inspect source availability."""
    if np.iscomplexobj(view.values):
        raise ValueError("invalid paid view")
    values = np.asarray(view.values, dtype=float)
    attempted = np.asarray(view.attempted)
    if (values.ndim != 2 or values.shape[0] != 24 or values.shape[1] < 2
            or attempted.shape != values.shape or attempted.dtype != np.bool_
            or view.hours.shape != (24,) or np.any(np.diff(view.hours) != 1)
            or np.isinf(values).any()
            or np.any(np.isfinite(values) & ~attempted)):
        raise ValueError("invalid paid view")
    result = []
    for node in range(values.shape[1]):
        found = np.flatnonzero(np.isfinite(values[:, node]))
        latest = int(found[-1]) if len(found) else -1
        result.append({
            "paid_count": int(len(found)),
            "last_success_age": int(len(values) - latest) if latest >= 0 else 25,
            "last_value": float(values[latest, node]) if latest >= 0 else 0.,
            "paid_mean": float(np.mean(values[found, node])) if len(found) else 0.,
            "has_value": bool(len(found)),
        })
    return {"decision_hour": int(view.hours[-1]) + 1, "nodes": result}


def propose_actions(model: GaussianWindowModel, view: PaidView, *, budget: int) -> dict[str, tuple[int, ...]]:
    """Three deterministic, predecision actions from the same paid view."""
    nodes = len(model.mean)
    budget = _integer(budget, "budget", minimum=1)
    if model.window != 24 or nodes < 2 or budget > nodes:
        raise ValueError("action proposal needs W=24 and a valid budget")
    # This validates the paid-only view before deriving any proposal.
    prior = posterior_window(model, view, before_next=True)
    hour = int(view.hours[-1]) + 1
    baseline = tuple((budget * hour + offset) % nodes for offset in range(budget))
    def canonical(action: tuple[int, ...]) -> tuple[int, ...]:
        return baseline if set(action) == set(baseline) else tuple(sorted(action))
    return {"public_periodic": baseline,
            "variance": canonical(select_information(model, prior, budget=budget, objective="variance")),
            "threshold_brier": canonical(select_information(
                model, prior, budget=budget, objective="threshold_brier"))}


def _shift_append(view: PaidView, selected: tuple[int, ...], observations: np.ndarray) -> PaidView:
    """Pure PaidView advance: all validation is complete before copied state changes."""
    nodes, window = view.values.shape[1], view.values.shape[0]
    if (view.attempted.shape != view.values.shape or view.attempted.dtype != np.bool_
            or view.hours.shape != (window,) or np.any(np.diff(view.hours) != 1)
            or np.isinf(view.values).any() or np.any(np.isfinite(view.values) & ~view.attempted)):
        raise ValueError("invalid paid view")
    if observations.shape != (len(selected),) or np.isinf(observations).any():
        raise ValueError("selected observations must be finite values or missing NaNs")
    values, attempted = view.values.copy(), view.attempted.copy()
    values[:-1], attempted[:-1] = values[1:], attempted[1:]
    values[-1], attempted[-1] = np.nan, False
    values[-1, list(selected)] = observations
    attempted[-1, list(selected)] = True
    hours = np.r_[view.hours[1:], view.hours[-1] + 1]
    return PaidView(_readonly(hours), _readonly(values), _readonly(attempted),
                    view.total_attempts + len(selected),
                    view.total_successes + int(np.isfinite(observations).sum()))


def rollout_branch(raw_future: np.ndarray, model: GaussianWindowModel, view: PaidView, *,
                   selected: tuple[int, ...], budget: int, full_weight: float,
                   hold_hours: int = 1) -> dict[str, object]:
    """Roll out a frozen action hold, then the public periodic continuation."""
    nodes = len(model.mean)
    raw = _real_matrix(raw_future, "raw_future", nodes=nodes)
    budget = _integer(budget, "budget", minimum=1)
    if model.window != 24 or nodes < 2 or budget > nodes:
        raise ValueError("branch replay needs W=24 and a valid budget")
    selected = _checked_selection(selected, nodes=nodes, budget=budget)
    alpha = _weight(full_weight)
    hold_hours = _integer(hold_hours, "hold_hours", minimum=1)
    if hold_hours > 24:
        raise ValueError("hold_hours must be in [1, 24]")
    diagonal = replace(model, spatial_covariance=np.diag(np.diag(model.spatial_covariance)))
    state = PaidView(_readonly(view.hours), _readonly(view.values), _readonly(view.attempted),
                     int(view.total_attempts), int(view.total_successes))
    scores, means = np.empty(len(raw)), np.empty((len(raw), nodes))
    attempted, acquired = np.zeros(raw.shape, dtype=bool), np.full(raw.shape, np.nan)
    base_hour = int(state.hours[-1]) + 1
    baseline = tuple((budget * base_hour + j) % nodes for j in range(budget))
    selected = baseline if set(selected) == set(baseline) else tuple(sorted(selected))
    for step, row in enumerate(raw):
        action = selected if step < hold_hours else tuple((budget * (base_hour + step) + j) % nodes
                                                  for j in range(budget))
        # Both experts start from precisely the same paid window; no double conditioning.
        full_prior = posterior_window(model, state, before_next=True)
        diagonal_prior = posterior_window(diagonal, state, before_next=True)
        observed = row[list(action)]
        full = condition_current(model, full_prior, action, observed)
        diag = condition_current(diagonal, diagonal_prior, action, observed)
        mixed = alpha * full.mean[:nodes] + (1. - alpha) * diag.mean[:nodes]
        means[step] = mixed
        scores[step] = np.partition(mixed, nodes - 2)[-2]
        attempted[step, list(action)] = True
        acquired[step, list(action)] = observed
        state = _shift_append(state, action, observed)
    return {"scores": _readonly(scores), "means": _readonly(means),
            "attempted": _readonly(attempted), "acquired": _readonly(acquired),
            "final_view": state}


def _counts(event: np.ndarray, valid: np.ndarray, alarm: np.ndarray) -> tuple[int, int, int, int]:
    positive = valid & event
    negative = valid & ~event
    return (int(np.sum(positive & ~alarm)), int(np.sum(negative & alarm)),
            int(positive.sum()), int(negative.sum()))


def sample_action_values(trace, model: GaussianWindowModel, *, budget: int,
                         full_weight: float, threshold: float, count: int = 48,
                         hold_hours: int = 1) -> dict[str, object]:
    """Sample causal action branches; truth is evaluator-only and post-action."""
    raw = _real_matrix(trace.values, "trace values", nodes=len(model.mean))
    budget = _integer(budget, "budget", minimum=1)
    alpha = _weight(full_weight)
    hold_hours = _integer(hold_hours, "hold_hours", minimum=1)
    if hold_hours > 24:
        raise ValueError("hold_hours must be in [1, 24]")
    if model.window != 24 or len(model.mean) < 2 or budget > len(model.mean) or not np.isfinite(threshold):
        raise ValueError("invalid action-value sampling parameters")
    grid = decision_grid(len(raw), count=count, window=24)
    truth = rolling_truth(trace)
    event = np.asarray(truth.field_event, dtype=bool)
    valid = np.asarray(truth.field_valid, dtype=bool)
    arm_names = ARMS if hold_hours == 1 else ARMS + (DWELL_ARM,)
    result: dict[str, object] = {"decision_hours": grid.tolist(), "features": [], "actions": [],
                                 "distinct_action_count": [], "event": [], "valid": [], "arms": {}}
    if hold_hours != 1:
        result["hold_hours"] = hold_hours
    arm_rows = {name: {"scores": [], "means": [], "attempted": [], "acquired": [],
                       "success_counts": [], "future_attempt_counts": [], "alarm": [], "fn": [], "fp": [],
                       "positive_valid_count": [], "negative_valid_count": []} for name in arm_names}
    for decision in grid:
        t = int(decision)
        view = _schedule_window(raw, t - 1, budget=budget, stride=budget)
        proposals = propose_actions(model, view, budget=budget)  # frozen before future tape is opened
        if hold_hours != 1:
            # This is a separately compiled 24-hour branch, not a redecision policy.
            proposals[DWELL_ARM] = proposals["public_periodic"]
        future_event, future_valid = event[t:t + 24], valid[t:t + 24]
        result["features"].append(paid_features(view))
        result["actions"].append({name: list(action) for name, action in proposals.items()})
        result["distinct_action_count"].append(len(set(proposals.values())))
        result["event"].append(future_event.tolist())
        result["valid"].append(future_valid.tolist())
        for name, action in proposals.items():
            branch = rollout_branch(raw[t:t + 24], model, view, selected=action,
                                    budget=budget, full_weight=alpha,
                                    hold_hours=(1 if name == "public_periodic" else hold_hours))
            alarm = np.asarray(branch["scores"]) >= threshold
            fn, fp, pos, neg = _counts(future_event, future_valid, alarm)
            row = arm_rows[name]
            for key in ("scores", "means", "attempted"):
                row[key].append(np.asarray(branch[key]).tolist())
            acquired = np.asarray(branch["acquired"])
            row["acquired"].append(np.where(np.isfinite(acquired), acquired, None).tolist())
            row["success_counts"].append(int(np.isfinite(branch["acquired"]).sum()))
            row["future_attempt_counts"].append(int(np.asarray(branch["attempted"]).sum()))
            row["alarm"].append(alarm.tolist())
            row["fn"].append(fn); row["fp"].append(fp)
            row["positive_valid_count"].append(pos); row["negative_valid_count"].append(neg)
    baseline = arm_rows["public_periodic"]
    compiled = arm_rows.get(DWELL_ARM)
    for name, row in arm_rows.items():
        delta_fn = (np.asarray(row["fn"]) - np.asarray(baseline["fn"])).tolist()
        delta_fp = (np.asarray(row["fp"]) - np.asarray(baseline["fp"])).tolist()
        row["delta_fn"], row["delta_fp"] = delta_fn, delta_fp
        row["pareto_win"] = [a <= 0 and b <= 0 and (a < 0 or b < 0) for a, b in zip(delta_fn, delta_fp)]
        row["fn_improvement_nonincreasing_fp"] = [a < 0 and b <= 0 for a, b in zip(delta_fn, delta_fp)]
        row["harmful_tradeoff"] = [a > 0 or b > 0 for a, b in zip(delta_fn, delta_fp)]
        # Counts are over decision cuts, never a sum across alternative actions.
        row["summary"] = {
            "pareto_wins": int(sum(row["pareto_win"])),
            "fn_improvements_nonincreasing_fp": int(sum(row["fn_improvement_nonincreasing_fp"])),
            "harmful_tradeoffs": int(sum(row["harmful_tradeoff"])),
            "fn": int(sum(row["fn"])), "fp": int(sum(row["fp"])),
            "positive_valid_count": int(sum(row["positive_valid_count"])),
            "negative_valid_count": int(sum(row["negative_valid_count"])),
        }
        if compiled is not None:
            compiled_fn = (np.asarray(row["fn"]) - np.asarray(compiled["fn"])).tolist()
            compiled_fp = (np.asarray(row["fp"]) - np.asarray(compiled["fp"])).tolist()
            row["delta_fn_vs_compiled"], row["delta_fp_vs_compiled"] = compiled_fn, compiled_fp
            row["pareto_win_vs_compiled"] = [
                a <= 0 and b <= 0 and (a < 0 or b < 0) for a, b in zip(compiled_fn, compiled_fp)]
            row["pareto_win_both_controls"] = [
                public and compiled_win for public, compiled_win in zip(
                    row["pareto_win"], row["pareto_win_vs_compiled"])]
            row["summary"].update({
                "pareto_wins_vs_compiled": int(sum(row["pareto_win_vs_compiled"])),
                "pareto_wins_both_controls": int(sum(row["pareto_win_both_controls"])),
            })
    result["arms"] = arm_rows
    result["hindsight_oracle_only"] = True
    result["causal_policy_or_validation"] = False
    return result


def _bound_dwell_parameters(reference, model, full_weight, threshold):
    alpha = _weight(full_weight)
    chronological = reference.get("chronological")
    parameters = (chronological.get("parameters") if isinstance(chronological, dict)
                  else reference.get("reference_parameters"))
    if (not isinstance(parameters, dict) or parameters.get("model") != _json_model(model)
            or parameters.get("full_weight") != alpha or parameters.get("threshold") != threshold):
        raise ValueError("dwell reference parameter binding mismatch")
    return alpha


def exact_dwell_ceiling(trace, model: GaussianWindowModel, *, budget: int, full_weight: float,
                        threshold: float, reference: dict, count: int = 48,
                        force_enumeration: bool = False, max_enumerated_windows: int = 4) -> dict[str, object]:
    """Exact per-cut D24 hindsight opportunities, not a policy or fixed-subset frontier."""
    raw = _real_matrix(trace.values, "trace values", nodes=len(model.mean))
    budget = _integer(budget, "budget", minimum=1)
    cap = _integer(max_enumerated_windows, "max_enumerated_windows", minimum=1)
    if (cap > 4 or model.window != 24 or len(model.mean) < 2 or budget > len(model.mean)
            or not np.isfinite(threshold) or not isinstance(force_enumeration, bool)):
        raise ValueError("invalid exact dwell ceiling parameters")
    alpha = _bound_dwell_parameters(reference, model, full_weight, threshold)
    grid = decision_grid(len(raw), count=count, window=24)
    if force_enumeration and (len(grid) != 4 or not getattr(trace, "audit", {}).get("source_free")):
        raise ValueError("forced enumeration is restricted to the four-window source-free gate")
    truth = rolling_truth(trace)
    event, valid = np.asarray(truth.field_event, dtype=bool), np.asarray(truth.field_valid, dtype=bool)
    names = ARMS + (DWELL_ARM,)
    if (reference.get("hold_hours") != 24 or reference.get("decision_hours") != grid.tolist()
            or set(reference.get("arms", {})) != set(names)):
        raise ValueError("dwell reference grid or arm identity changed")

    def replay(view, future, action, hold, ref_name, index, labels, mask):
        branch = rollout_branch(future, model, view, selected=action, budget=budget,
                                full_weight=alpha, hold_hours=hold)
        alarm = np.asarray(branch["scores"]) >= threshold
        fn, fp, pos, neg = _counts(labels, mask, alarm)
        acquired = np.asarray(branch["acquired"])
        expected = {"scores": np.asarray(branch["scores"]).tolist(),
                    "means": np.asarray(branch["means"]).tolist(),
                    "attempted": np.asarray(branch["attempted"]).tolist(),
                    "acquired": np.where(np.isfinite(acquired), acquired, None).tolist(),
                    "alarm": alarm.tolist(), "fn": fn, "fp": fp,
                    "positive_valid_count": pos, "negative_valid_count": neg,
                    "future_attempt_counts": int(np.asarray(branch["attempted"]).sum()),
                    "success_counts": int(np.isfinite(acquired).sum())}
        row = reference["arms"][ref_name]
        if any(len(row.get(key, ())) != len(grid) or row[key][index] != value
               for key, value in expected.items()):
            raise ValueError(f"dwell reference replay mismatch: {ref_name} window {index}")
        if expected["future_attempt_counts"] != 24 * budget:
            raise ValueError("dwell branch changed attempted acquisition cost")
        return fn, fp

    windows, eligible = [], []
    for index, decision in enumerate(grid):
        t = int(decision)
        view = _schedule_window(raw, t - 1, budget=budget, stride=budget)
        proposals = propose_actions(model, view, budget=budget)
        proposals[DWELL_ARM] = proposals["public_periodic"]
        labels, mask = event[t:t + 24], valid[t:t + 24]
        features = paid_features(view)
        if (view.total_attempts != 24 * budget or len(reference.get("features", ())) != len(grid)
                or sum(node["paid_count"] for node in features["nodes"]) != view.total_successes
                or reference["features"][index] != features
                or len(reference.get("actions", ())) != len(grid)
                or reference["actions"][index] != {name: list(proposals[name]) for name in names}
                or len(reference.get("distinct_action_count", ())) != len(grid)
                or reference["distinct_action_count"][index] != len(set(proposals.values()))
                or len(reference.get("event", ())) != len(grid) or reference["event"][index] != labels.tolist()
                or len(reference.get("valid", ())) != len(grid) or reference["valid"][index] != mask.tolist()):
            raise ValueError(f"dwell reference paid history, action or truth mismatch: window {index}")
        future = raw[t:t + 24]
        public = replay(view, future, proposals["public_periodic"], 1, "public_periodic", index, labels, mask)
        compiled = replay(view, future, proposals[DWELL_ARM], 24, DWELL_ARM, index, labels, mask)
        zero_controls = [name for name, errors in (("public_periodic", public), (DWELL_ARM, compiled))
                         if sum(errors) == 0]
        record = {"index": index, "decision_hour": t, "controls": {
            "public_periodic": {"fn": public[0], "fp": public[1]},
            DWELL_ARM: {"fn": compiled[0], "fp": compiled[1]}}}
        if zero_controls and not force_enumeration:
            record.update(status="pruned", reason="zero_error_control_strict_pareto_impossible",
                          zero_error_controls=zero_controls, evaluated_subsets=0)
        else:
            eligible.append((record, view, future, proposals, labels, mask, public, compiled))
        windows.append(record)
    if len(eligible) > cap:
        raise ValueError("exact dwell enumeration window cap exceeded")

    subset_count = comb(len(model.mean), budget)
    for record, view, future, proposals, labels, mask, public, compiled in eligible:
        rows = []
        for subset in combinations(range(len(model.mean)), budget):
            branch = rollout_branch(future, model, view, selected=subset, budget=budget,
                                    full_weight=alpha, hold_hours=24)
            alarm = np.asarray(branch["scores"]) >= threshold
            fn, fp, _, _ = _counts(labels, mask, alarm)
            if int(np.asarray(branch["attempted"]).sum()) != 24 * budget:
                raise ValueError("dwell branch changed attempted acquisition cost")
            wins = [fn <= control[0] and fp <= control[1] and (fn < control[0] or fp < control[1])
                    for control in (public, compiled)]
            for name in (DWELL_ARM, "variance", "threshold_brier"):
                if set(subset) == set(proposals[name]):
                    replay(view, future, subset, 24, name, record["index"], labels, mask)
            rows.append({"subset": list(subset), "fn": fn, "fp": fp,
                         "win_vs_public": wins[0], "win_vs_compiled": wins[1],
                         "win_both_controls": all(wins),
                         "attempts": int(np.asarray(branch["attempted"]).sum()),
                         "successes": int(np.isfinite(branch["acquired"]).sum())})
        if len(rows) != subset_count:
            raise ValueError("incomplete exact subset coverage")
        frontier = [row for row in rows if not any(
            other["fn"] <= row["fn"] and other["fp"] <= row["fp"]
            and (other["fn"] < row["fn"] or other["fp"] < row["fp"]) for other in rows)]
        record.update(status="enumerated", evaluated_subsets=len(rows), expected_subsets=subset_count,
                      subsets=rows, best_frontier=frontier,
                      any_win_both_controls=any(row["win_both_controls"] for row in rows))
    return {"windows": windows, "unique_improving_windows": sum(
        bool(row.get("any_win_both_controls")) for row in windows),
        "enumerated_windows": len(eligible), "pruned_windows": len(windows) - len(eligible),
        "subsets_per_enumerated_window": subset_count, "hold_hours": 24,
        "hindsight_oracle_only": True, "causal_policy_or_validation": False,
        "training_target": False, "full_fixed_subset_frontier": False,
        "scope_warnings": ["illegal_hindsight_not_teacher_or_training_target",
                           "per_window_opportunity_not_global_policy_optimality",
                           "pruned_windows_not_evaluated_for_fixed_subset_frontier"]}


def exact_fixed_control_probe(trace, model: GaussianWindowModel, *, budget: int, full_weight: float,
                              threshold: float, reference: dict, ceiling: dict, count: int = 48,
                              max_candidates: int = 4) -> dict[str, object]:
    """Prove or exclude constant held subsets against aggregate public errors."""
    raw = _real_matrix(trace.values, "trace values", nodes=len(model.mean))
    budget = _integer(budget, "budget", minimum=1)
    cap = _integer(max_candidates, "max_candidates", minimum=1)
    if cap > 4 or model.window != 24 or budget > len(model.mean) or not np.isfinite(threshold):
        raise ValueError("invalid fixed-control probe parameters")
    alpha = _bound_dwell_parameters(reference, model, full_weight, threshold)
    grid = decision_grid(len(raw), count=count, window=24)
    canonical = list(combinations(range(len(model.mean)), budget))
    windows = ceiling.get("windows", [])
    arms = reference.get("arms", {})
    if (count not in (4, 48) or len(windows) != count or reference.get("decision_hours") != grid.tolist()
            or reference.get("hold_hours") != 24 or ceiling.get("hold_hours") != 24
            or set(arms) != set(ARMS + (DWELL_ARM,))
            or ceiling.get("subsets_per_enumerated_window") != len(canonical)):
        raise ValueError("fixed-control reference or ceiling grid changed")
    controls = {}
    for name in ("public_periodic", DWELL_ARM):
        row = arms[name]
        if any(len(row.get(field, ())) != count for field in ("fn", "fp")):
            raise ValueError("fixed-control reference controls incomplete")
        controls[name] = {"fn": sum(row["fn"]), "fp": sum(row["fp"])}
    public = controls["public_periodic"]
    if public["fn"] != 0 or public["fp"] <= 0:
        raise ValueError("fixed-control lower bound requires zero public FN and positive FP")
    cached = {subset: [] for subset in canonical}
    enumerated, pruned = [], []
    for index, (t, window) in enumerate(zip(grid, windows)):
        expected_controls = {name: {"fn": arms[name]["fn"][index], "fp": arms[name]["fp"][index]}
                             for name in controls}
        if (window.get("index") != index or window.get("decision_hour") != int(t)
                or window.get("controls") != expected_controls):
            raise ValueError("fixed-control cached window or controls changed")
        if window.get("status") == "pruned":
            zero = [name for name, value in expected_controls.items() if value["fn"] + value["fp"] == 0]
            if (not zero or window.get("reason") != "zero_error_control_strict_pareto_impossible"
                    or window.get("zero_error_controls") != zero or window.get("evaluated_subsets") != 0
                    or "subsets" in window):
                raise ValueError("invalid cached window pruning proof")
            pruned.append(index)
        elif window.get("status") == "enumerated":
            rows = window.get("subsets", [])
            if (window.get("evaluated_subsets") != len(canonical)
                    or window.get("expected_subsets") != len(canonical)
                    or [row.get("subset") for row in rows] != [list(s) for s in canonical]):
                raise ValueError("incomplete canonical cached subset table")
            for subset, row in zip(canonical, rows):
                fn, fp, attempts, successes = (row.get(k) for k in ("fn", "fp", "attempts", "successes"))
                labels, mask = reference["event"][index], reference["valid"][index]
                if len(labels) != 24 or len(mask) != 24:
                    raise ValueError("invalid cached truth window")
                positive = sum(bool(label) and bool(valid) for label, valid in zip(labels, mask))
                negative = sum(not bool(label) and bool(valid) for label, valid in zip(labels, mask))
                if (any(not isinstance(v, int) or isinstance(v, bool) for v in (fn, fp, attempts, successes))
                        or min(fn, fp, successes) < 0 or fn > positive or fp > negative
                        or attempts != 24 * budget or successes > attempts):
                    raise ValueError("invalid cached subset counts")
                wins = [fn <= c["fn"] and fp <= c["fp"] and (fn < c["fn"] or fp < c["fp"])
                        for c in expected_controls.values()]
                if [row.get("win_vs_public"), row.get("win_vs_compiled"), row.get("win_both_controls")] != [
                        wins[0], wins[1], all(wins)]:
                    raise ValueError("invalid cached subset win flags")
                cached[subset].append({"index": index, "fn": fn, "fp": fp,
                                       "attempts": attempts, "successes": successes})
            enumerated.append(index)
        else:
            raise ValueError("unknown cached window status")
    if (len(enumerated) != 4 if count == 48 else len(enumerated) > 4):
        raise ValueError("fixed-control enumeration scope changed")
    if (ceiling.get("enumerated_windows") != len(enumerated)
            or ceiling.get("pruned_windows") != len(pruned)):
        raise ValueError("cached window coverage changed")
    results, survivors = [], []
    for subset in canonical:
        rows = cached[subset]
        known_fn, known_fp = sum(r["fn"] for r in rows), sum(r["fp"] for r in rows)
        reason = ("known_fn_exceeds_zero_public_fn" if known_fn > 0 else
                  "known_fp_reaches_public_fp" if known_fp >= public["fp"] else None)
        record = {"subset": list(subset), "known_fn": known_fn, "known_fp": known_fp,
                  "known_window_indices": enumerated, "status": "lower_bound_pruned" if reason else "pending"}
        if reason:
            record["reason"] = reason
        else:
            survivors.append((subset, record))
        results.append(record)
    if len(survivors) > cap:
        raise ValueError("fixed-control candidate cap exceeded")
    truth = rolling_truth(trace)
    event, valid = np.asarray(truth.field_event, dtype=bool), np.asarray(truth.field_valid, dtype=bool)
    for index, t in enumerate(grid):
        t = int(t)
        view = _schedule_window(raw, t - 1, budget=budget, stride=budget)
        if (reference["event"][index] != event[t:t + 24].tolist()
                or reference["valid"][index] != valid[t:t + 24].tolist()
                or reference["features"][index] != paid_features(view)):
            raise ValueError("fixed-control paid history or truth changed")
    for subset, record in survivors:
        rows = list(cached[subset])
        for index in pruned:
            t = int(grid[index])
            labels, mask = event[t:t + 24], valid[t:t + 24]
            view = _schedule_window(raw, t - 1, budget=budget, stride=budget)
            if (reference["event"][index] != labels.tolist() or reference["valid"][index] != mask.tolist()
                    or reference["features"][index] != paid_features(view)):
                raise ValueError("fixed-control paid history or truth changed")
            branch = rollout_branch(raw[t:t + 24], model, view, selected=subset, budget=budget,
                                    full_weight=alpha, hold_hours=24)
            fn, fp, _, _ = _counts(labels, mask, np.asarray(branch["scores"]) >= threshold)
            attempts = int(np.asarray(branch["attempted"]).sum())
            if attempts != 24 * budget:
                raise ValueError("fixed-control acquisition cost changed")
            rows.append({"index": index, "fn": fn, "fp": fp, "attempts": attempts,
                         "successes": int(np.isfinite(branch["acquired"]).sum())})
        rows.sort(key=lambda row: row["index"])
        for row in rows:
            index = row["index"]
            row["decision_hour"] = int(grid[index])
            row["controls"] = windows[index]["controls"]
            row["comparison"] = {}
            for name, control in row["controls"].items():
                dfn, dfp = row["fn"] - control["fn"], row["fp"] - control["fp"]
                row["comparison"][name] = {"delta_fn": dfn, "delta_fp": dfp,
                    "strict_pareto_win": dfn <= 0 and dfp <= 0 and (dfn < 0 or dfp < 0),
                    "harm": dfn > 0 or dfp > 0}
        fn, fp = sum(r["fn"] for r in rows), sum(r["fp"] for r in rows)
        wins = fn <= public["fn"] and fp <= public["fp"] and (fn < public["fn"] or fp < public["fp"])
        record.update(status="complete", windows=rows, fn=fn, fp=fp, dominates_public=wins)
    return {"controls": controls, "subsets": results, "candidate_count": len(survivors),
            "any_constant_subset_dominates_public": any(r.get("dominates_public", False) for r in results),
            "hindsight_oracle_only": True, "causal_policy_or_validation": False, "training_target": False,
            "fresh_confirmation": False, "full_fixed_subset_frontier": False,
            "scope_warnings": ["illegal_hindsight_not_teacher_or_training_target",
                               "public_dominance_only_not_full_fixed_subset_frontier"]}
