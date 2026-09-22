"""Frozen factorial assembly; source loading is separate from numerical replay."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_model as model
from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_metrics as metrics
from autorole.data.epa_aqs_pm25_tplus2_task_loss_factorial_checks import selector_mechanism_check
from autorole.data.epa_aqs_pm25_event_profile import (
    change_label, fit_change_calibration, load_event_profile_config, sha256_path,
)
from autorole.data.epa_aqs_pm25_development import load_boundary
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility import _sentinels

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_tplus2_task_loss_factorial.yaml"
CONFIG_SHA256 = "23f053d45cdf8d1835dc33b51869cf47625747117a46ed7e9c57b0a21c23d59d"


def load_factorial_config(path=DEFAULT_CONFIG):
    if sha256_path(path) != CONFIG_SHA256:
        raise ValueError("factorial config differs from frozen design")
    return yaml.safe_load(Path(path).read_text())


def _validate_config(config):
    if config != load_factorial_config():
        raise ValueError("factorial evaluation config differs from frozen design")


def load_parents(config):
    _validate_config(config)
    parents = config["parents"]
    result = {}
    for key in ("development_boundary", "event_profile", "acquisition_result", "predictive_result"):
        relative = Path(parents[key])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid factorial parent path")
        path = ROOT / relative
        if sha256_path(path) != parents[f"{key}_sha256"]:
            raise ValueError(f"factorial parent identity mismatch: {key}")
        if path.suffix == ".json":
            result[key] = json.loads(path.read_text())
    if result["predictive_result"].get("decision") != parents["predictive_result_decision"]:
        raise ValueError("predictive parent decision changed")
    return result


def prepare_fields(traces, config, causal):
    """Calibrate and fit each development year once, then reuse its complete plan."""
    _validate_config(config)
    allowed = {(str(spec[f"{kind}_deployment"]), int(spec[f"{kind}_year"]))
               for spec in config["source"]["fields"] for kind in ("fit", "evaluation")}
    if set(traces) != allowed:
        raise ValueError("factorial trace roster differs from frozen development fields")
    if any((trace.deployment, trace.year) != key for key, trace in traces.items()):
        raise ValueError("factorial trace identity differs from its lookup key")
    recipe = load_event_profile_config()["labels"]["fit_ar95_spatial_change"]
    offsets = {name: int(row["utc_offset_hours"])
               for name, row in load_boundary()["deployments"].items()}
    cache, prepared = {}, {}
    for spec in config["source"]["fields"]:
        name = spec["id"]
        fit_key = (spec["fit_deployment"], spec["fit_year"])
        key = (spec["evaluation_deployment"], spec["evaluation_year"])
        trace = traces[key]
        sentinels = _sentinels(causal, name)
        if fit_key not in cache:
            fit_trace = traces[fit_key]
            calibration = fit_change_calibration(fit_trace, ridge=float(recipe["ridge"]),
                quantile=float(recipe["absolute_residual_fit_quantile"]))
            fit_label = change_label(fit_trace, calibration, minimum_nodes=int(recipe["minimum_changing_nodes"]))
            plan = model.fit_factorial_plan(fit_trace, fit_label, sentinels, offsets[fit_key[0]])
            plan["calibration_sha256"] = calibration.sha256
            cache[fit_key] = calibration, plan
        calibration, plan = cache[fit_key]
        if tuple(plan["sentinels"]) != sentinels or plan["offset"] != offsets[key[0]]:
            raise ValueError("shared fit calibration or local clock differs")
        label = change_label(trace, calibration, minimum_nodes=int(recipe["minimum_changing_nodes"]))
        prepared[name] = (trace, label, plan)
    return prepared


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _regret(label, plan, replay, reference, score, future_score, probability):
    if replay["schedule"] == model.CEILING:
        return {"decision_target_regret_applicable": False}
    target = np.asarray(replay["decision_hours"], dtype=int) + 2
    values = model.severity(label)
    sentinels = values[target][:, plan["sentinels"]]
    def utility(result):
        pair_values = values[target[:, None], result["pairs"][target]]
        return model.utility(np.column_stack((sentinels, pair_values)))
    regret = utility(reference) - utility(replay)
    if not len(regret) or np.any(regret < -1e-12):
        raise ValueError("future utility reference does not dominate selected target utility")
    report = {
        "decision_target_regret_applicable": True,
        "decision_target_regret_decisions": len(target),
        "decision_target_regret_units": "AR95_normalized_severity",
        "decision_target_regret_mean": float(regret.mean()),
        "decision_target_regret_median": float(np.median(regret)),
        "decision_target_regret_p95": float(np.quantile(regret, 0.95)),
        "decision_target_regret_max": float(regret.max()),
    }
    if probability:
        truth = label.field_event[target].astype(float)
        loss_regret = (score[target] - truth) ** 2 - (future_score[target] - truth) ** 2
        if np.any(loss_regret < -1e-12):
            raise ValueError("future task-loss reference does not minimize target loss")
        report["decision_target_brier_regret_mean"] = float(loss_regret.mean())
        report["decision_target_brier_regret_max"] = float(loss_regret.max())
    return report


def policy_matrix():
    cells = [(schedule, decoder) for schedule in (*model.SELECTORS, *model.CONTROLS)
             for decoder in model.DECODERS]
    return tuple(cells + [(model.DIAGNOSTIC, model.DECODERS[1]),
                         (model.FUTURE_UTILITY, model.DECODERS[0]),
                         (model.FUTURE_LOSS, model.DECODERS[1]),
                         (model.CEILING, model.DECODERS[0])])


def _policy(schedule, decoder):
    return f"{schedule}__{decoder}"


def comparison_matrix():
    comparisons = []
    for selector in model.SELECTORS:
        for decoder in model.DECODERS:
            comparisons.extend((_policy(selector, decoder), _policy(control, decoder), "candidate")
                               for control in model.CONTROLS)
    diagnostic = _policy(model.DIAGNOSTIC, model.DECODERS[1])
    comparisons.extend((diagnostic, _policy(schedule, model.DECODERS[1]), "diagnostic")
                       for schedule in (model.SELECTORS[1], *model.CONTROLS))
    comparisons.append((_policy(model.CONTROLS[0], model.DECODERS[1]),
                        _policy(model.CONTROLS[0], model.DECODERS[0]), "decoder_only"))
    return tuple(comparisons)


def evaluate_prepared_fields(prepared, config, *, require_annual=True):
    """Shared evaluator; short fixtures exercise the same matrix and gate paths."""
    _validate_config(config)
    fields = tuple(spec["id"] for spec in config["source"]["fields"])
    if set(prepared) != set(fields):
        raise ValueError("factorial prepared field roster differs from design")
    if require_annual and any(len(label.field_event) != 8760 for _, label, _ in prepared.values()):
        raise ValueError("factorial experiment requires full annual fields")
    for spec in config["source"]["fields"]:
        trace, label, _ = prepared[spec["id"]]
        if trace.deployment == "detroit" or trace.year == 2024:
            raise ValueError("held data supplied to factorial evaluator")
        if require_annual and (trace.deployment, trace.year) != (
                spec["evaluation_deployment"], spec["evaluation_year"]):
            raise ValueError("factorial evaluation source identity differs from its field")
        plan = prepared[spec["id"]][2]
        if require_annual and (plan.get("fit_deployment"), plan.get("fit_year")) != (
                spec["fit_deployment"], spec["fit_year"]):
            raise ValueError("factorial fit source identity differs from its field")
        if trace.values.shape != label.severity.shape:
            raise ValueError("factorial trace and label shape differ")
    model.assert_philadelphia_reuse(prepared[fields[0]][2], prepared[fields[1]][2])
    statistics = config["statistics"]
    replays, mechanisms, rows, fits = {}, {}, [], {}
    for field in fields:
        trace, label, plan = prepared[field]
        # Keep fit artifacts and outer-fold provenance, not fit design matrices.
        fits[field] = _json_value(plan)
        for phase in (0, 1):
            schedules = {name: model.replay_schedule(trace, label, plan, name, phase)
                         for name in dict.fromkeys(schedule for schedule, _ in policy_matrix())}
            decoded = {(schedule, decoder): model.decode_schedule(
                trace, label, plan, schedules[schedule], decoder, plan["offset"])
                for schedule, decoder in policy_matrix()}
            future_score = decoded[(model.FUTURE_LOSS, model.DECODERS[1])]["score"]
            for schedule, decoder in policy_matrix():
                raw = schedules[schedule]
                result = decoded[(schedule, decoder)]
                if schedule != model.CEILING and not np.all(raw["attempted"].sum(axis=1) == 4):
                    raise ValueError("factorial acquisition budget differs between hours")
                probability = decoder == model.DECODERS[1]
                work = dict(raw["work"])
                work["decoder_MACs_per_scored_hour"] = (
                    int(plan["decoder_final"]["model"]["weights"].size) if probability else 0)
                work.update(_regret(label, plan, raw, schedules[model.FUTURE_UTILITY],
                                     result["score"], future_score, probability))
                name = _policy(schedule, decoder)
                row = {"field": field, "phase": phase, "policy": name,
                       "selector": schedule, "decoder": decoder,
                       "action_sha256": result["action_fingerprint"],
                       "decoder_fingerprint": result["decoder_fingerprint"],
                       "admission_eligible": result["admission_eligible"],
                       **metrics.metric_row(label, result["score"], work, result["threshold"],
                                             probability_score=probability)}
                rows.append(row)
                replays[(field, phase, name)] = {**row, "score": result["score"], "months": raw["months"]}
            for row in rows[-20:]:
                if row["decoder"] == model.DECODERS[1] and row["selector"] in (*model.SELECTORS, *model.CONTROLS):
                    inherited = replays[(field, phase, _policy(row["selector"], model.DECODERS[0]))]
                    if row["action_sha256"] != inherited["action_sha256"]:
                        raise RuntimeError("decoder columns have different acquisition actions")
                    row["same_action_decoder_onset_AP_gain"] = (
                        row["onset"]["average_precision"] - inherited["onset"]["average_precision"])
            for selector in (*model.SELECTORS, model.DIAGNOSTIC):
                mechanisms[(field, phase, selector)] = selector_mechanism_check(
                    trace, label, plan, selector, phase, plan["offset"])

    comparisons, lookup = [], {}
    for field in fields:
        label = prepared[field][1]
        for phase in (0, 1):
            for left, right, kind in comparison_matrix():
                try:
                    comparison = metrics.paired_month(field=field, phase=phase,
                        left=replays[(field, phase, left)], right=replays[(field, phase, right)],
                        label=label, base_seed=int(statistics["bootstrap_seed"]),
                        samples=int(statistics["paired_month_bootstrap_samples"]),
                        minimum_onsets=int(statistics["minimum_onsets_per_month"]),
                        minimum_months=int(statistics["minimum_comparable_months"]))
                    comparison["valid"] = True
                except ValueError as error:
                    comparison = {"field": field, "phase": phase, "left": left, "right": right,
                                  "valid": False, "failure": str(error),
                                  "paired_month_mean_ap_difference_bootstrap_95": None}
                comparison["kind"] = kind
                comparisons.append(comparison)
                lookup[(field, phase, left, right)] = comparison

    controls = {_policy(selector, decoder): tuple(_policy(control, decoder) for control in model.CONTROLS)
                for selector in model.SELECTORS for decoder in model.DECODERS}
    gates = {}
    for selector in model.SELECTORS:
        for decoder in model.DECODERS:
            name = _policy(selector, decoder)
            reference = model.FUTURE_UTILITY if decoder == model.DECODERS[0] else model.FUTURE_LOSS
            gates[name] = metrics.candidate_gate(candidate=name, fields=fields,
                controls=controls[name], reference=_policy(reference, decoder), rows=replays,
                comparisons=lookup, mechanisms=mechanisms, selector=selector)
    diagnostic = metrics.diagnostic_gate(diagnostic=_policy(model.DIAGNOSTIC, model.DECODERS[1]),
        fields=fields, comparators=(_policy(model.SELECTORS[1], model.DECODERS[1]),
                                   *controls[_policy(model.SELECTORS[1], model.DECODERS[1])]),
        reference=_policy(model.FUTURE_LOSS, model.DECODERS[1]), rows=replays,
        comparisons=lookup, mechanisms=mechanisms, selector=model.DIAGNOSTIC)
    decoder_only = metrics.decoder_only_gate(fields=fields,
        masked_static=_policy(model.CONTROLS[0], model.DECODERS[1]),
        inherited_static=_policy(model.CONTROLS[0], model.DECODERS[0]),
        rows=replays, comparisons=lookup)
    eligible = tuple(name for name, gate in gates.items() if gate["pass"])
    selected, rankings = metrics.select_candidate(candidates=tuple(controls),
        controls_by_candidate=controls, fields=fields, rows=replays)
    if eligible:
        selected, _ = metrics.select_candidate(candidates=eligible, controls_by_candidate=controls,
                                               fields=fields, rows=replays)
    counts = (len(rows), len(comparisons), len(mechanisms), len(replays), len(lookup))
    if counts != (160, 256, 24, 160, 256):
        raise RuntimeError(f"factorial matrix incomplete or duplicated: {counts}")
    decision = ("LEGAL_TASK_LOSS_FACTORIAL_PASS" if eligible else
                "PAST_INFORMATION_DIAGNOSTIC_ONLY" if diagnostic["pass"] else
                "DECODER_ONLY_FINDING" if decoder_only["pass"] else
                "EPA_TPLUS2_BOUNDED_FAMILY_REJECTED")
    if not require_annual:
        decision = "SOURCE_FREE_SHAPE_CHECK_ONLY"
    return {"schema": "autorole.epa_aqs_pm25_tplus2_task_loss_factorial_result", "schema_version": 1,
            "id": config["id"], "config_sha256": CONFIG_SHA256,
            "parents": dict(config["parents"]),
            "rows": rows, "comparisons": comparisons, "fits": fits,
            "mechanism_checks": {"__".join(map(str, key)): value for key, value in mechanisms.items()},
            "candidate_rankings": rankings, "candidate_gates": gates, "selected_candidate": selected,
            "diagnostic_gate": diagnostic, "decoder_only_gate": decoder_only, "decision": decision,
            "checks": {"rows": len(rows), "comparisons": len(comparisons),
                       "selector_mechanism_checks": len(mechanisms), "philadelphia_fit_reused": True,
                       "annual_inputs": require_annual, "held_values_opened": False},
            "boundaries": dict(config["boundaries"])}
