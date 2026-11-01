"""Frozen numerical gas-pilot comparisons; underlying evidence is not authenticated here."""
from collections import defaultdict
from datetime import datetime
from numbers import Real
import numpy as np

from .gas_costs import validate_cost_report

SEEDS = (0, 1, 2)
THRESHOLDS = (0., .005, .02, .1)
_UNBOUND_CACHE = object()


def trial_metrics(logits, label, *, retain_work=False):
    x = np.asarray(logits, dtype=np.float64)
    if x.shape != (60, 10) or not np.isfinite(x).all():
        raise ValueError("trial logits must be finite [60,10]")
    if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)) or not 0 <= label < 10:
        raise ValueError("label must be integer0through9")
    shifted = x - x.max(axis=1, keepdims=True)
    if not np.isfinite(shifted).all():
        raise ValueError("logit differences exceed finite range")
    nll = np.log(np.exp(shifted).sum(axis=1)) - shifted[:, int(label)]
    predicted = x.argmax(axis=1)
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion[int(label)], predicted, 1)
    result = {"nll_nats": float(nll.mean()), "accuracy": float(np.mean(predicted == label)),
              "confusion": confusion.tolist(), "readouts": 60}
    if retain_work:
        from .gas_metric_work import metric_work_record
        result["work_record"] = metric_work_record(x, label)
    return result


def arm_id(mode, threshold=None):
    if mode in ("HELD_CONTEXT_H8", "DIRECT_CONTEXT_H1", "LOCAL_EXIT"):
        if threshold not in THRESHOLDS:
            raise ValueError("threshold is outside frozen gate set")
        return f"{mode}:{threshold:.12g}"
    if mode == "LOCAL_CACHE":
        if threshold not in (0, 16, 64):
            raise ValueError("cache threshold is outside frozen set")
        return f"{mode}:{int(threshold)}"
    if threshold is not None:
        raise ValueError("ungated arm has no threshold")
    return mode


def _index(rows, *, require_costs=True):
    groups = defaultdict(dict)
    for row in rows:
        if (not isinstance(row["seed"], (int, np.integer))
                or row["seed"] not in SEEDS or isinstance(row["seed"], (bool, np.bool_))):
            raise ValueError("every frozen seed0,1,2 must be retained")
        if not isinstance(row["trial_id"], str) or not row["trial_id"]:
            raise ValueError("trial_id must be a nonempty recorded identity")
        key = (row["seed"], row["trial_id"])
        if key in groups[row["arm"]]:
            raise ValueError("duplicate seed/trial result")
        if (not isinstance(row["day"], str) or not row["day"]
                or not isinstance(row["label"], (int, np.integer))
                or not 0 <= row["label"] < 10 or isinstance(row["label"], (bool, np.bool_))):
            raise ValueError("invalid independent trial metadata")
        if len(row["day"]) != 8 or not row["day"].isascii():
            raise ValueError("recorded day must be ASCII YYYYMMDD")
        datetime.strptime(row["day"], "%Y%m%d")
        fields = ("nll_nats", "accuracy") + (("local_macs", "application_tx_bytes", "feedback_tx_bytes") if require_costs else ())
        for field in fields:
            if (isinstance(row[field], (bool, np.bool_)) or not isinstance(row[field], Real)
                    or not np.isfinite(row[field]) or row[field] < 0):
                raise ValueError("metrics/costs must be finite nonnegative")
        if row["accuracy"] > 1:
            raise ValueError("accuracy must be a fraction")
        groups[row["arm"]][key] = dict(row)
    if "FULL" not in groups:
        raise ValueError("FULL reference is missing")
    reference = groups["FULL"]
    if {key[0] for key in reference} != set(SEEDS):
        raise ValueError("all three seeds are required")
    for seed in SEEDS:
        if {r["label"] for (s, _), r in reference.items() if s == seed} != set(range(10)):
            raise ValueError("all ten gas classes are required for each seed")
        if {trial for s, trial in reference if s == seed} != {trial for s, trial in reference if s == SEEDS[0]}:
            raise ValueError("seed trial identities differ")
        for (s, trial), row in reference.items():
            if s == seed and (row["day"], row["label"]) != (reference[(SEEDS[0], trial)]["day"], reference[(SEEDS[0], trial)]["label"]):
                raise ValueError("same trial day/label differs across seeds")
    for name, group in groups.items():
        if group.keys() != reference.keys():
            raise ValueError(f"arm {name} differs from paired shared workload")
        if any((r["day"], r["label"]) != (reference[k]["day"], reference[k]["label"]) for k, r in group.items()):
            raise ValueError("paired day/label metadata changed")
    return groups


def _mean(group, field, seed=None):
    seeds = SEEDS if seed is None else (seed,)
    return float(np.mean([np.mean([np.mean([r[field] for (s, _), r in group.items()
                                           if s == item and r["label"] == gas]) for gas in range(10)])
                          for item in seeds]))


def evaluate_joint_gates(rows, *, c_parity=False, c_action_mismatches=None,
                         compiled_equal=False, fidelity_by_seed=None,
                         fit_selected_cache_threshold=_UNBOUND_CACHE):
    """Select only H8; missing parity/cost/compiled evidence cannot pass."""
    normalized, cost_validation = [], {"missing_reports": 0, "incomplete_reports": 0, "complete_reports": 0}
    for original in rows:
        row = dict(original)
        if "cost_report" not in row:
            cost_validation["missing_reports"] += 1
        else:
            report = validate_cost_report(row["cost_report"])
            if report["binding"] != {key: row[key] for key in ("arm", "seed", "trial_id")}:
                raise ValueError("typed cost report binding differs from evaluated trial/arm/seed")
            for field, value in report["gate_scalars"].items():
                if field in row and (isinstance(row[field], (bool, np.bool_)) or row[field] != value):
                    raise ValueError("scalar gate cost differs from typed rollout cost report")
                row[field] = value
            row["cost_report"] = report
            cost_validation["complete_reports" if report["coverage"]["complete"] else "incomplete_reports"] += 1
        normalized.append(row)
    groups = _index(normalized)
    if fit_selected_cache_threshold is _UNBOUND_CACHE:
        raise ValueError("FIT-selected cache threshold binding is required")
    if fit_selected_cache_threshold is not None and fit_selected_cache_threshold not in (0, 16, 64):
        raise ValueError("FIT-selected cache threshold is outside frozen set")
    summary = {name: {field: _mean(group, field) for field in
                     ("nll_nats", "accuracy", "local_macs", "application_tx_bytes", "feedback_tx_bytes")}
               for name, group in groups.items()}
    full = summary["FULL"]
    def quality(name, reference="FULL"):
        a, b = summary[name], summary[reference]
        return a["nll_nats"] <= b["nll_nats"] + .02 and a["accuracy"] >= b["accuracy"] - .02
    def order(name):
        return summary[name]["local_macs"], summary[name]["application_tx_bytes"], name
    h8 = [arm_id("HELD_CONTEXT_H8", value) for value in THRESHOLDS]
    h1 = [arm_id("DIRECT_CONTEXT_H1", value) for value in THRESHOLDS]
    fixed = h8 + h1 + [arm_id("LOCAL_EXIT", value) for value in THRESHOLDS]
    fixed += [arm_id("LOCAL_CACHE", value) for value in (0, 16, 64)]
    fixed += ["FULL", "CHEAP", "BEST_STATIC", "CONTEXT_ONLY", "CONTEXT_ONLY_FULL", "PRESTIMULUS_FULL"]
    if any(name not in groups for name in fixed):
        raise ValueError("all frozen strong controls must be retained, including failures")
    eligible_h8 = [name for name in h8 if quality(name)]
    selected = min(eligible_h8, key=order) if eligible_h8 else None
    eligible_h1 = [name for name in h1 if quality(name)]
    direct = min(eligible_h1, key=order) if eligible_h1 else None
    no_context = [name for name in groups if name.split(":")[0] in
                  {"FULL", "CHEAP", "BEST_STATIC", "CONTEXT_ONLY", "CONTEXT_ONLY_FULL", "LOCAL_EXIT", "LOCAL_CACHE"}
                  and (not name.startswith("LOCAL_CACHE:") or fit_selected_cache_threshold is not None
                       and name == arm_id("LOCAL_CACHE", fit_selected_cache_threshold))
                  and quality(name)]
    strongest_local = min(no_context, key=order)
    useful = ("CHEAP" in summary and full["nll_nats"] <= summary["CHEAP"]["nll_nats"] - .02
              and full["accuracy"] >= summary["CHEAP"]["accuracy"] + .02)
    confound = ("PRESTIMULUS_FULL" in summary
                and full["nll_nats"] <= summary["PRESTIMULUS_FULL"]["nll_nats"] - .02)
    fid = fidelity_by_seed or {}
    required_fidelity = {"FULL", "CHEAP", selected} if selected is not None else set()
    fidelity = bool(required_fidelity) and set(fid) == set(SEEDS) and all(
        required_fidelity.issubset(fid[seed]) and all(
            np.isfinite(fid[seed][arm]["nll_degradation"]) and np.isfinite(fid[seed][arm]["accuracy_loss"])
            and fid[seed][arm]["nll_degradation"] <= .02 and fid[seed][arm]["accuracy_loss"] <= .02
            for arm in required_fidelity) for seed in SEEDS)
    coverage = cost_validation["missing_reports"] == cost_validation["incomplete_reports"] == 0
    gates = {"full_usefulness": bool(useful), "prestimulus_confound": bool(confound),
             "H8_quality_eligible": selected is not None,
             "integer_fidelity_each_seed": bool(fidelity and c_parity is True
                 and isinstance(c_action_mismatches, (int, np.integer))
                 and not isinstance(c_action_mismatches, (bool, np.bool_)) and c_action_mismatches == 0),
             "compiled_twin_equal": compiled_equal is True, "cost_coverage_complete": bool(coverage),
             "opportunity": False, "context_causal_gain": False, "persistence_gain": False}
    if selected is not None:
        candidate = summary[selected]
        gates["opportunity"] = candidate["local_macs"] <= .85 * full["local_macs"]
        gates["context_causal_gain"] = candidate["local_macs"] <= .85 * summary[strongest_local]["local_macs"]
        if direct is not None:
            gates["persistence_gain"] = bool(quality(selected, direct)
                and candidate["local_macs"] <= 1.05 * summary[direct]["local_macs"]
                and candidate["feedback_tx_bytes"] <= .2 * summary[direct]["feedback_tx_bytes"])
    return {"selected_H8": selected, "best_eligible_H1": direct, "best_eligible_contextfree": strongest_local,
            "summary": summary, "gates": gates, "joint_pass": all(gates.values()), "publication_ready": False,
            "cost_validation": cost_validation,
            "scope": "Numerical gates only; source/parity/cost evidence must independently qualify"}


def paired_day_effects(rows, candidate, reference="FULL"):
    """Group paired trial effects by day; no CI or tick-level population claim."""
    groups = _index(rows)
    effects = defaultdict(list)
    for key, row in groups[candidate].items():
        effects[row["day"]].append({"seed": key[0], "trial_id": key[1], "label": row["label"],
                                    "delta_nll_nats": row["nll_nats"] - groups[reference][key]["nll_nats"]})
    return dict(sorted(effects.items()))
