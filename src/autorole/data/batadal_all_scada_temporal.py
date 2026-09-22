"""Frozen temporal accumulation audit on the retained all-SCADA D1 statistic.

This is deliberately a post-parent transform: it refits neither the D1 model nor
the empirical tail mapping, and it never uses Dataset04 to select a parameter.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.batadal import BatadalData
from autorole.data.batadal_pressure_metrics import detection_metrics
from autorole.data import batadal_all_scada_rootcause as parent
from autorole.data.batadal_all_scada_temporal_config import validate as validate_temporal_config


RESULT_SCHEMA = "autorole.batadal-all-scada-temporal-result.v1"
WINDOWS = (3, 4, 6, 8, 12, 24)
WARMUP = 24
REFRACTORY = 24
MAX_FALSE_ALARMS_PER_1000 = 10.0


def _statistic(values: np.ndarray, *, label: str = "statistic") -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not len(result) or not np.all(np.isfinite(result)):
        raise ValueError(f"BATADAL temporal {label} is invalid")
    return result


def higher_quantile(values: np.ndarray, quantile: float = 0.99) -> float:
    """Frozen q99/higher calibration threshold, with no permissive tie rule."""

    value = _statistic(values, label="calibration values")
    if not np.isfinite(quantile) or not 0.0 < float(quantile) < 1.0:
        raise ValueError("BATADAL temporal quantile is invalid")
    return float(np.quantile(value, float(quantile), method="higher"))


def causal_two_of_w(exceeded: np.ndarray, window: int, *, suppress_first: int = 0) -> np.ndarray:
    """Causal inclusive, truncated 2-of-W qualification trace."""

    hit = np.asarray(exceeded)
    if hit.ndim != 1 or not len(hit) or hit.dtype != bool or window not in WINDOWS or not 0 <= suppress_first <= len(hit):
        raise ValueError("BATADAL temporal count inputs are invalid")
    active = np.zeros(hit.shape, dtype=bool)
    for index in range(len(hit)):
        active[index] = int(np.sum(hit[max(0, index - window + 1) : index + 1])) >= 2
    active[:suppress_first] = False
    return active


def refractory_emissions(active: np.ndarray, *, refractory: int = REFRACTORY, suppress_first: int = 0) -> np.ndarray:
    """Emit directly from active state, with strictly-more-than-24 separation."""

    value = np.asarray(active)
    if value.ndim != 1 or value.dtype != bool or refractory != REFRACTORY or not 0 <= suppress_first <= len(value):
        raise ValueError("BATADAL temporal refractory inputs are invalid")
    emitted = np.zeros(value.shape, dtype=bool)
    last = -refractory - 1
    for index, is_active in enumerate(value):
        if index >= suppress_first and is_active and index - last > refractory:
            emitted[index] = True
            last = index
    return emitted


def causal_ewma_positive_excess(statistic: np.ndarray, base_threshold: float, window: int) -> np.ndarray:
    """Reset-zero causal EWMA: update with x_t before testing its threshold."""

    value = _statistic(statistic)
    if window not in WINDOWS or not np.isfinite(base_threshold) or base_threshold <= 0.0:
        raise ValueError("BATADAL temporal EWMA inputs are invalid")
    lam = 2.0 / (window + 1.0)
    state = np.empty(value.shape, dtype=np.float64)
    previous = 0.0
    for index, score in enumerate(value):
        excess = max(0.0, score / base_threshold - 1.0)
        previous = lam * excess + (1.0 - lam) * previous
        state[index] = previous
    return state


def _trace(active: np.ndarray, *, suppress_first: int = 0) -> dict[str, list[bool]]:
    active = np.asarray(active, dtype=bool)
    if active.ndim != 1:
        raise ValueError("BATADAL temporal active trace is invalid")
    emitted = refractory_emissions(active, suppress_first=suppress_first)
    return {"active": active.tolist(), "emitted": emitted.tolist()}


def _count_trace(statistic: np.ndarray, threshold: float, window: int, *, suppress_first: int = 0) -> dict[str, Any]:
    value = _statistic(statistic)
    if not np.isfinite(threshold):
        raise ValueError("BATADAL temporal count threshold is invalid")
    raw = value > threshold
    active = causal_two_of_w(raw, window, suppress_first=suppress_first)
    emitted = refractory_emissions(active, suppress_first=suppress_first)
    return {"raw_exceedance": raw.tolist(), "active": active.tolist(), "emitted": emitted.tolist()}


def _consecutive2_trace(statistic: np.ndarray, threshold: float, *, suppress_first: int = 0) -> dict[str, Any]:
    """Selector-calibrated persistence-2 control, distinct from 2-of-W."""

    value = _statistic(statistic)
    if not np.isfinite(threshold) or not 0 <= suppress_first <= len(value):
        raise ValueError("BATADAL temporal consecutive control inputs are invalid")
    raw = value > threshold
    active = np.zeros(raw.shape, dtype=bool)
    run = 0
    for index, hit in enumerate(raw):
        run = run + 1 if hit else 0
        active[index] = run >= 2
    active[:suppress_first] = False
    return {"raw_exceedance": raw.tolist(), "active": active.tolist(),
            "emitted": refractory_emissions(active, suppress_first=suppress_first).tolist()}


def _ewma_trace(statistic: np.ndarray, base_threshold: float, window: int, h: float, *, suppress_first: int = 0) -> dict[str, Any]:
    value = _statistic(statistic)
    state = causal_ewma_positive_excess(value, base_threshold, window)
    if not np.isfinite(h):
        raise ValueError("BATADAL temporal EWMA threshold is invalid")
    active = state > h
    active[:suppress_first] = False
    emitted = refractory_emissions(active, suppress_first=suppress_first)
    return {"raw_exceedance": (value > base_threshold).tolist(), "state": state.tolist(),
            "active": active.tolist(), "emitted": emitted.tolist()}


def select_largest_count_window(selector_statistic: np.ndarray, base_threshold: float) -> tuple[int | None, dict[str, dict[str, Any]]]:
    """Largest declared W whose selector trace has no emitted alarm."""

    candidates = {str(window): _count_trace(selector_statistic, base_threshold, window) for window in WINDOWS}
    selected = [window for window in WINDOWS if not any(candidates[str(window)]["emitted"])]
    return (max(selected) if selected else None), candidates


def _safe_rate(emitted: Sequence[bool]) -> dict[str, float | int]:
    alarms = int(np.sum(np.asarray(emitted, dtype=bool)))
    hours = len(emitted)
    if not hours:
        raise ValueError("BATADAL temporal normal exposure is empty")
    return {"emitted_false_alarms": alarms, "safe_hours": hours, "emitted_false_alarms_per_1000_safe_hours": 1000.0 * alarms / hours}


def _per_event(active: np.ndarray, emitted: np.ndarray, raw: np.ndarray | None, data: BatadalData) -> dict[str, dict[str, int]]:
    output = {}
    for event in data.attack_intervals:
        section = slice(event.start_step, event.end_step_exclusive)
        item = {"active_hours": int(np.sum(active[section])), "emitted_hours": int(np.sum(emitted[section]))}
        if raw is not None:
            item["raw_exceedance_hours"] = int(np.sum(raw[section]))
        output[event.attack_id] = item
    return output


def _score_development(trace: Mapping[str, Any], data: BatadalData) -> dict[str, Any]:
    active = np.asarray(trace["active"], dtype=bool)
    emitted = np.asarray(trace["emitted"], dtype=bool)
    raw = None if "raw_exceedance" not in trace else np.asarray(trace["raw_exceedance"], dtype=bool)
    truth = np.asarray(data.official_attack_mask, dtype=bool)
    if active.shape != truth.shape or emitted.shape != truth.shape or np.any(truth[:WARMUP]):
        raise ValueError("BATADAL temporal development truth boundary is invalid")
    evaluable = np.arange(len(truth)) >= WARMUP
    tp = int(np.sum(active & truth & evaluable)); fp = int(np.sum(active & ~truth & evaluable))
    tn = int(np.sum(~active & ~truth & evaluable)); fn = int(np.sum(~active & truth & evaluable))
    safe = int(np.sum(~truth & evaluable)); false = int(np.sum(emitted & ~truth & evaluable))
    return {**trace, "metrics": detection_metrics(active, emitted, truth, data.attack_intervals),
            "evaluable_metrics": {"warmup_rows_forced_safe": WARMUP, "evaluable_safe_hours": safe,
              "emitted_false_alarms": false, "emitted_false_alarms_per_1000_evaluable_safe_hours": 1000.0 * false / safe,
              "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn}},
            "per_event_stage_counts": _per_event(active, emitted, raw, data)}


def _retained_cell(retained_parent: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        cell = retained_parent["cells"]["all_scada_predictive"]
        if not isinstance(cell, Mapping):
            raise TypeError
        return cell
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL temporal retained predictive parent is incomplete") from exc


def reconstruct_all_scada_predictive_statistic(data: BatadalData, parent_config: Mapping[str, Any], retained_parent: Mapping[str, Any]) -> dict[str, Any]:
    """Replay the parent all-SCADA predictive score with only retained parameters."""

    parent._validate_frozen_boundary(data, parent_config)
    cell = _retained_cell(retained_parent)
    try:
        parameters = cell["model_parameters"]
        ridge, counts = parameters["ridge"], np.asarray(parameters["status_counts"], dtype=np.int64)
        cont, status, dev_cont, dev_status, _ = parent._select_modality(data, parent_config, "all_scada")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("BATADAL temporal retained model parameters are invalid") from exc
    normal_cont = parent.causal_ridge_predictive_scores(cont, status, data.normal.timestamps, ridge)
    dev_cont = parent.causal_ridge_predictive_scores(dev_cont, dev_status, data.development_timestamps, ridge)
    normal_status = parent.score_causal_status(status, data.normal.timestamps, counts)
    dev_status_score = parent.score_causal_status(dev_status, data.development_timestamps, counts)
    normal_score = np.concatenate((normal_cont, normal_status), axis=1)
    development_score = np.concatenate((dev_cont, dev_status_score), axis=1)
    reference, calibration = slice(7008, 7884), slice(7884, 8761)
    calibration_pvalues = parent.add_one_upper_tail_pvalues(normal_score[reference], normal_score[calibration])
    cal_statistic = np.mean(-np.log(calibration_pvalues), axis=1)
    statistic = np.mean(-np.log(parent.add_one_upper_tail_pvalues(normal_score[reference], development_score)), axis=1)
    statistic[:WARMUP] = 0.0
    threshold = higher_quantile(cal_statistic)
    raw, active, emitted = parent.strict_persisted_alarm_trace(statistic, threshold)
    try:
        expected = cell["audit"]
        checks = {"threshold_exact": threshold == float(cell["threshold"]), "statistic_exact": statistic.tolist() == expected["statistic"],
                  "raw_exceedance_exact": raw.tolist() == expected["raw_exceedance"], "active_exact": active.tolist() == expected["active"],
                  "emitted_exact": emitted.tolist() == expected["emitted"], "metrics_exact": detection_metrics(active, emitted, data.official_attack_mask, data.attack_intervals) == cell["metrics"]}
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL temporal retained parent audit is incomplete") from exc
    if not all(checks.values()):
        raise ValueError(f"BATADAL temporal parent replay changed: {checks}")
    return {"threshold": threshold, "calibration_statistic": cal_statistic.tolist(), "statistic": statistic.tolist(), "raw_exceedance": raw.tolist(), "active": active.tolist(), "emitted": emitted.tolist(), "metrics": cell["metrics"], "parent_replay": checks, "model_parameters_reused": True,
            "calibration_p_equal_one_diagnostics": {"count": int(np.sum(calibration_pvalues == 1.0)), "fraction": float(np.mean(calibration_pvalues == 1.0)), "by_channel_count": np.sum(calibration_pvalues == 1.0, axis=0).astype(int).tolist(), "by_channel_fraction": np.mean(calibration_pvalues == 1.0, axis=0).tolist()}}


def _candidate_result(kind: str, selector: np.ndarray, monitor: np.ndarray, development: np.ndarray, data: BatadalData, *, count_window: int | None = None) -> dict[str, Any]:
    base = higher_quantile(selector)
    if kind == "split_consecutive2":
        selector_trace = _consecutive2_trace(selector, base)
        monitor_trace = _consecutive2_trace(monitor, base)
        development_trace = _consecutive2_trace(development, base, suppress_first=WARMUP)
        return {"eligible": True, "selected_window": None,
                "params": {"base_threshold": base, "comparison": "strict_greater_than", "persistence": 2, "refractory": REFRACTORY,
                           "rule": "selector_calibrated_consecutive_2_control"},
                "selector": selector_trace, "monitor": monitor_trace,
                "selector_false_alarm_rate": _safe_rate(selector_trace["emitted"]),
                "monitor_false_alarm_rate": _safe_rate(monitor_trace["emitted"]),
                "prospective": _score_development(development_trace, data)}
    if kind == "count":
        window, candidates = select_largest_count_window(selector, base)
        make = lambda values, w, suppress_first: _count_trace(values, base, w, suppress_first=suppress_first)
        params: dict[str, Any] = {"base_threshold": base, "comparison": "strict_greater_than", "rule": "causal_inclusive_truncated_2_of_W"}
    else:
        window = count_window
        if window not in WINDOWS:
            return {"eligible": False, "selected_window": None, "params": {"base_threshold": base, "window_source": "count_2ofW"}, "selector_false_alarm_rate": None, "monitor_false_alarm_rate": None, "prospective": None}
        selector_state = causal_ewma_positive_excess(selector, base, window)
        h = higher_quantile(selector_state)
        candidates = {str(window): {"h": h, **_ewma_trace(selector, base, window, h)}}
        make = lambda values, w, suppress_first: _ewma_trace(values, base, w, h, suppress_first=suppress_first)
        params = {"base_threshold": base, "comparison": "strict_greater_than", "rule": "causal_reset_zero_ewma_positive_excess_update_then_compare", "window_source": "count_2ofW", "lambda": 2.0 / (window + 1.0), "h": h}
    output: dict[str, Any] = {"eligible": window is not None, "selected_window": window, "params": params, "selector_candidates": candidates}
    if window is None:
        output.update({"selector_false_alarm_rate": None, "monitor_false_alarm_rate": None, "prospective": None})
        return output
    selector_trace = make(selector, window, 0)
    monitor_trace = make(monitor, window, 0)
    development_trace = make(development, window, WARMUP)
    output.update({"selector": selector_trace, "monitor": monitor_trace, "selector_false_alarm_rate": _safe_rate(selector_trace["emitted"]),
                   "monitor_false_alarm_rate": _safe_rate(monitor_trace["emitted"]), "prospective": _score_development(development_trace, data)})
    return output


def temporal_gate(count: Mapping[str, Any], ewma: Mapping[str, Any], split_consecutive2: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Gate only predeclared temporal successors; persistence-1 never advances."""

    def passed(value: Mapping[str, Any], *, needs_window: bool) -> bool:
        if value.get("prospective") is None or (needs_window and value.get("selected_window") is None):
            return False
        rates = (value["selector_false_alarm_rate"], value["monitor_false_alarm_rate"])
        dev = value["prospective"]
        return (all(float(rate["emitted_false_alarms_per_1000_safe_hours"]) <= MAX_FALSE_ALARMS_PER_1000 for rate in rates)
                and sum(dev["metrics"]["operational_episode_hits"]) == 7
                and dev["evaluable_metrics"]["emitted_false_alarms_per_1000_evaluable_safe_hours"] <= MAX_FALSE_ALARMS_PER_1000)
    count_pass, ewma_pass = passed(count, needs_window=True), passed(ewma, needs_window=True)
    split_pass = False if split_consecutive2 is None else passed(split_consecutive2, needs_window=False)
    if split_pass:
        decision = "ADVANCE_SPLIT_CALIBRATION_SIGNAL_TEMPORAL_NOT_NECESSARY"
    elif count_pass and ewma_pass:
        decision = "ADVANCE_TEMPORAL_BOTH"
    elif count_pass:
        decision = "ADVANCE_TEMPORAL_COUNT"
    elif ewma_pass:
        decision = "ADVANCE_TEMPORAL_EWMA"
    else:
        decision = "REJECT_TEMPORAL_ACCUMULATION"
    return {"count_arm_gate_pass": count_pass, "ewma_arm_gate_pass": ewma_pass,
            "count_eligible_successor": bool(count_pass and not split_pass),
            "ewma_eligible_successor": bool(ewma_pass and not split_pass),
            "split_consecutive2_control_gate_pass": split_pass, "maximum_false_alarms_per_1000": MAX_FALSE_ALARMS_PER_1000,
            "required_operational_episode_hits": 7, "decision": decision}


def run_batadal_all_scada_temporal(data: BatadalData, parent_config: Mapping[str, Any], retained_parent: Mapping[str, Any]) -> dict[str, Any]:
    """Run the frozen selector/monitor temporal accumulation comparison."""

    replay = reconstruct_all_scada_predictive_statistic(data, parent_config, retained_parent)
    calibration = _statistic(np.asarray(replay["calibration_statistic"]), label="calibration statistic")
    if len(calibration) != 877 or len(replay["statistic"]) != 4177:
        raise ValueError("BATADAL temporal frozen split changed")
    selector, monitor = calibration[:438], calibration[438:]
    development = _statistic(np.asarray(replay["statistic"]), label="development statistic")
    control_trace = {"raw_exceedance": replay["raw_exceedance"], "active": replay["active"], "emitted": replay["emitted"]}
    persistence_one_raw = development > float(replay["threshold"])
    persistence_one_active = persistence_one_raw.copy()
    persistence_one_active[:WARMUP] = False
    persistence_one = {
        "raw_exceedance": persistence_one_raw.tolist(),
        **_trace(persistence_one_active, suppress_first=WARMUP),
    }
    control = _score_development(control_trace, data)
    split_consecutive2 = _candidate_result("split_consecutive2", selector, monitor, development, data)
    count = _candidate_result("count", selector, monitor, development, data)
    ewma = _candidate_result("ewma", selector, monitor, development, data, count_window=count["selected_window"])
    persistence_one_result = _score_development(persistence_one, data)
    return {"schema": RESULT_SCHEMA, "source_scope": "retained_all_scada_predictive_parent_with_dataset03_selector_monitor_and_consumed_dataset04_only",
            "parent_replay": replay,
            "arms": {"exact_control": {"eligible": False, **control}, "split_consecutive2_control": {"eligible": True, **split_consecutive2},
                     "persistence1_diagnostic": {"eligible": False, **persistence_one_result}, "count_2ofW": count, "ewma_normalized_excess": ewma},
            "gate": temporal_gate(count, ewma, split_consecutive2), "boundaries": {"parent_model_parameters_reused": True, "parent_statistic_replayed_exactly": True, "selector_monitor_reset_separately": True, "dataset04_state_reset": True, "dataset04_warmup_updates_but_outputs_forced_safe": True, "persistence1_diagnostic_noneligible": True, "split_consecutive2_is_calibration_control": True, "dataset04_is_consumed_development_not_confirmation": True, "no_dataset04_tuning_or_reselection": True}}


def _validate_temporal_config(config: Mapping[str, Any]) -> None:
    """Keep this executor fail-closed even when called outside the YAML loader."""

    validate_temporal_config(config)


def _validate_retained_parent_binding(
    config: Mapping[str, Any], retained_parent: Mapping[str, Any]
) -> None:
    """Require the retained result to agree with the config's explicit parent facts."""

    try:
        binding = config["parents"]["all_scada_modality_capacity"]
        expected = binding["expected_all_scada_predictive"]
        cell = _retained_cell(retained_parent)
        actual_decision = retained_parent["gate"]["decision"]
        actual_hits = cell["metrics"]["operational_episode_hits"]
        actual_false_rate = cell["evaluable_metrics"][
            "emitted_false_alarms_per_1000_evaluable_safe_hours"
        ]
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL temporal retained parent binding is incomplete") from exc
    if (
        actual_decision != binding["expected_decision"]
        or float(cell["threshold"]) != float(expected["threshold"])
        or list(actual_hits) != list(expected["episode_hits"])
        or float(actual_false_rate)
        != float(expected["evaluable_false_alarms_per_1000_safe_hours"])
    ):
        raise ValueError("BATADAL temporal retained parent binding changed")


def run_batadal_all_scada_temporal_accumulation_rootcause(
    data: BatadalData, config: Mapping[str, Any], parent_config: Mapping[str, Any], retained_parent: Mapping[str, Any]
) -> dict[str, Any]:
    """Config-bearing entry point used by the bounded root-cause runner."""

    _validate_temporal_config(config)
    _validate_retained_parent_binding(config, retained_parent)
    result = run_batadal_all_scada_temporal(data, parent_config, retained_parent)
    result["boundaries"].update({str(key): value for key, value in config.get("boundaries", {}).items()})
    return result


def run_temporal_accumulation(data: BatadalData, parent_config: Mapping[str, Any], retained_parent: Mapping[str, Any]) -> dict[str, Any]:
    """Compatibility name for the bounded temporal accumulation task."""

    return run_batadal_all_scada_temporal(data, parent_config, retained_parent)


__all__ = ["MAX_FALSE_ALARMS_PER_1000", "REFRACTORY", "RESULT_SCHEMA", "WARMUP", "WINDOWS", "causal_ewma_positive_excess", "causal_two_of_w", "higher_quantile", "reconstruct_all_scada_predictive_statistic", "refractory_emissions", "run_batadal_all_scada_temporal", "run_batadal_all_scada_temporal_accumulation_rootcause", "run_temporal_accumulation", "select_largest_count_window", "temporal_gate"]
