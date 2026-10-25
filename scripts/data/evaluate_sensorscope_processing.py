#!/usr/bin/env python3
"""Frozen development comparison of paid-history record-selection controls."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import prepare_sensorscope_processing as preparation

from autorole.data.sensorscope_processing import CANDIDATES, fit_history, metrics, replay_policy, screen_gate, static_trace
from autorole.utils.provenance import file_evidence

TRACE_FIELDS = ("actions", "predictions", "selected_values", "selector_values", "cache_before", "age_before", "record_events_per_bin")


def _target(means):
    mask = np.isfinite(means).all(axis=1)
    truth = np.full(len(means), np.nan)
    truth[mask] = means[mask].min(axis=1)
    return truth, mask


def _summary(name, trace, truth, mask, dates, bins_per_day):
    return {"name": name, "metrics": metrics(trace["predictions"], truth, mask), "costs": trace["costs"],
            "daily": [{"date": day, **metrics(trace["predictions"][i * bins_per_day:(i + 1) * bins_per_day],
                       truth[i * bins_per_day:(i + 1) * bins_per_day], mask[i * bins_per_day:(i + 1) * bins_per_day])}
                      for i, day in enumerate(dates)]}


def _rank(item, fit=False):
    quality = item["fit_metrics"] if fit else item["metrics"]
    cost = item["fit_costs"] if fit else item["costs"]
    return (quality["mean_missed_minimum_celsius"], quality["p95_missed_minimum_celsius"],
            cost["raw_record_processing_events"], item["station_ids"])


def evaluate_matrix(data, cfg):
    means, counts = data["means"], data["raw_counts"]
    ids = data["station_ids"].tolist()
    fit_bins = int(data["fit_bins"])
    bins_per_day = cfg["quality"]["bins_per_calendar_day"]
    fit_dates, dev_dates = cfg["source"]["fit_dates"], cfg["source"]["development_dates"]
    if ids != cfg["source"]["station_ids"] or data["dates"].tolist() != fit_dates + dev_dates or means.shape != counts.shape or means.shape != (len(fit_dates + dev_dates) * bins_per_day, len(ids)) or fit_bins != len(fit_dates) * bins_per_day:
        raise ValueError("prepared matrix/cohort/date/split identity")
    truth, mask = _target(means)
    daily = mask.reshape(-1, bins_per_day).sum(axis=1)
    if not (daily >= cfg["quality"]["minimum_joint_bins_per_day"]).all():
        raise ValueError("quality gate must precede policy evaluation")
    fitted = fit_history(means, fit_bins)
    fit_truth, fit_mask = truth[:fit_bins], mask[:fit_bins]
    dev_truth, dev_mask = truth[fit_bins:], mask[fit_bins:]
    static_pairs, static_singletons = [], []
    for size, table in ((1, static_singletons), (2, static_pairs)):
        for chosen in combinations(range(len(ids)), size):
            trace = static_trace(means[fit_bins:], counts[fit_bins:], ids, chosen)
            fit_trace = static_trace(means[:fit_bins], counts[:fit_bins], ids, chosen)
            name = "static_" + "_".join(str(ids[i]) for i in chosen)
            item = _summary(name, trace, dev_truth, dev_mask, dev_dates, bins_per_day)
            item.update(station_ids=[ids[i] for i in chosen], fit_metrics=metrics(fit_trace["predictions"], fit_truth, fit_mask), fit_costs=fit_trace["costs"])
            table.append(item)
    train_selected = min(static_pairs, key=lambda item: _rank(item, fit=True))
    hindsight = min(static_pairs, key=_rank)
    profiles, traces = {}, {}
    for name in (*CANDIDATES, "cyclic_pair"):
        variants = (False, True) if name in CANDIDATES else (False,)
        for redact in variants:
            label = name + ("__selector_cut" if redact else "")
            trace = replay_policy(name, means, counts, ids, fit_bins, fitted, redact_selector_values=redact)
            profiles[label] = _summary(label, trace, dev_truth, dev_mask, dev_dates, bins_per_day)
            traces[label] = trace
    compiled_name = "retain_colder_cyclic_probe__compiled"
    compiled = replay_policy("retain_colder_cyclic_probe", means, counts, ids, fit_bins, fitted, compiled=True)
    normal = traces["retain_colder_cyclic_probe"]
    if compiled["costs"] != normal["costs"] or any(not np.array_equal(compiled[field], normal[field], equal_nan=True) for field in TRACE_FIELDS):
        raise ValueError("exact compiled control differs: invalid instrument")
    profiles[compiled_name] = _summary(compiled_name, compiled, dev_truth, dev_mask, dev_dates, bins_per_day)
    traces[compiled_name] = compiled
    value_blind = [*static_singletons, *static_pairs, profiles["cyclic_pair"],
                   *(profiles[name + "__selector_cut"] for name in CANDIDATES)]
    gates = {name: screen_gate(profiles[name], hindsight, profiles[name + "__selector_cut"], value_blind,
                              cfg["gate"]["mean_improvement_fraction_atleast"], cfg["gate"]["numeric_tolerance_celsius"])
             for name in CANDIDATES}
    full = static_trace(means[fit_bins:], counts[fit_bins:], ids, range(len(ids)))
    full_profile = _summary("all_nodes_reference_outside_K2_budget", full, dev_truth, dev_mask, dev_dates, bins_per_day)
    common_records = int(counts[:fit_bins].sum())
    common_reports = fit_bins * len(ids)
    for item in (*static_singletons, *static_pairs, *profiles.values(), full_profile):
        item["combined_fit_and_online_record_events"] = common_records + item["costs"]["raw_record_processing_events"]
        item["combined_fit_and_online_report_events"] = common_reports + item["costs"]["report_events"]
    daily_deltas = {name: [{"date": a["date"], "mean_loss_change_celsius_vs_train_selected_static":
                                  a["mean_missed_minimum_celsius"] - b["mean_missed_minimum_celsius"]}
                          for a, b in zip(profiles[name]["daily"], train_selected["daily"], strict=True)]
                    for name in CANDIDATES}
    output = {"policy_scores_computed": True, "source_task_admitted": True,
              "fit_parameters": {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in fitted.items()},
              "static_pairs": static_pairs, "static_singletons": static_singletons, "profiles": profiles,
              "train_selected_static_pair": train_selected["name"], "hindsight_best_development_static_pair": hindsight["name"],
              "hindsight_reference_is_deployable": False, "all_nodes_reference": full_profile,
              "common_offline_fit_record_events": common_records, "common_offline_fit_report_events": common_reports,
              "compiled_trace_and_cost_parity": True, "primary_gates": gates,
              "legal_history_headroom_screen_positive": any(gate["passes"] for gate in gates.values()),
              "daily_paired_changes_descriptive_only": daily_deltas, "scored_development_bins": int(dev_mask.sum()),
              "executed_development_bins": len(dev_mask), "role_neural_int8_or_handover_admitted": False,
              "interpretation": "Consumed-development record allocation only; logical query/record/report/membership counts, no physical timing, energy, radio or confirmation claim."}
    arrays = {f"{name}___{field}": trace[field] for name, trace in traces.items() for field in TRACE_FIELDS}
    return output, arrays


def evaluate_stage(cfg, provenance, output):
    output = preparation.stage_output("evaluate", explicit=output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"schema": "autorole.sensorscope.processing-evaluation.v1", "complete": False, "provenance": provenance,
              "temperature_parsed_columns_1based": [9], "other_weather_field_text_decoded": False}
    try:
        report["resources"] = preparation.resources()
        prepared, directory = preparation.fixed_success("prepared")
        if not preparation.same_launch(prepared["provenance"], provenance):
            raise ValueError("prepared source launch mismatch")
        report["input_bindings"] = [file_evidence(directory / "result.json", purpose="prepared_quality_gate")]
        if not prepared["task_eligible"]:
            report.update(complete=True, source_task_admitted=False, policy_scores_computed=False,
                          status="QUALITY_GATE_FAILED_NO_POLICY_RUN", legal_history_headroom_screen_positive=False)
        else:
            path = directory / "prepared.npz"
            binding = next(item for item in prepared["artifacts"] if Path(item["path"]).name == path.name)
            if path.stat().st_size != binding["size_bytes"] or preparation.sha(path.read_bytes()) != binding["sha256"]:
                raise ValueError("prepared matrix SHA/size")
            report["input_bindings"].append(file_evidence(path, purpose="prepared_temperature_matrix"))
            with np.load(path, allow_pickle=False) as stored:
                data = {key: stored[key].copy() for key in stored.files}
            evaluated, traces = evaluate_matrix(data, cfg)
            np.savez_compressed(output / "trajectories.npz", **traces)
            report.update(evaluated, complete=True)
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return preparation.report_finish(output, report, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=preparation.CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg, provenance = preparation.load_protocol(args.config)
    output = preparation.stage_output("evaluate", explicit=args.output)
    result = evaluate_stage(cfg, provenance, output)
    print(json.dumps({"complete": result["complete"], "screen_positive": result.get("legal_history_headroom_screen_positive"), "error": result.get("terminal_error")}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
