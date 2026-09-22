#!/usr/bin/env python3
"""Post-hoc timing/cost arithmetic on existing EPA artifacts, without replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import yaml

ROOT = Path(__file__).resolve().parents[2]
FACTORIAL = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_tplus2_task_loss_factorial_v1.json"
PROFILE = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_pollution_event_profile_v1.json"
OUTPUT = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_event_timing_audit_v1.json"


def timing_audit(result, profile, *, window, minimum_observed, attempts, sentinels):
    if not (window >= minimum_observed >= 1 and attempts >= sentinels >= 0):
        raise ValueError("invalid observation history budget")
    rows = []
    for field, fit in result["fits"].items():
        baseline = next(row for row in result["rows"] if row["field"] == field
            and row["phase"] == 0 and row["selector"] == "fit_static_responder_pair"
            and row["decoder"] == "inherited_second_largest_severity")
        durations = baseline["episodes"]["durations_hours"]
        if not durations or any(not isinstance(d, int) or d <= 0 for d in durations):
            raise ValueError("invalid native event durations")
        nodes = len(fit["node_ids"])
        rolling = profile["fields"][field]["who_24h_spatial_exceedance"]
        rows.append({
            "field": field, "nodes": nodes, "AR95_episodes": len(durations),
            "AR95_duration_median_hours": statistics.median(durations),
            "AR95_duration_mean_hours": statistics.mean(durations),
            "AR95_single_hour_episode_fraction": sum(d == 1 for d in durations) / len(durations),
            "ideal_new_acquisition_at_delay2_episode_overlap_fraction": sum(d >= 3 for d in durations) / len(durations),
            "ideal_new_acquisition_at_delay2_remaining_event_hour_fraction": sum(max(d - 2, 0) for d in durations) / sum(durations),
            "WHO_existing_profile_episodes": rolling["independent_episodes"],
            "WHO_existing_profile_duration_median_hours": rolling["duration_hours_p50_p90_max"][0],
            "minimum_samples_per_rolling_window": minimum_observed,
            "cold_start_earliest_recipe_eligible_hour": minimum_observed,
            "cold_start_complete_history_hour_with_hourly_samples": window,
            "attempt_capacity_per_window": attempts * window,
            "all_node_minimum_history_demand_per_window": nodes * minimum_observed,
            "valid_window_count_upper_bound_without_anchors": min(nodes, math.floor(attempts * window / minimum_observed)),
            "valid_window_count_upper_bound_with_continuous_anchors": min(nodes, sentinels + math.floor((attempts - sentinels) * window / minimum_observed)),
            "eligible_cold_window_by_deadline": {str(h): h >= minimum_observed for h in (0, 2, 6, 18, 24)},
        })
    return {
        "schema": "autorole.epa_aqs_event_timing_artifact_audit.v1", "rows": rows,
        "decision": "REJECT_NAIVE_ROLLING_LABEL_SWAP_WITH_FREE_HISTORY",
        "interpretation": {
            "duration_analysis_is_posthoc": True,
            "delay2_overlap_is_for_new_acquisition_not_total_system_detection": True,
            "cold_start_assumes_no_prior_paid_observations": True,
            "history_count_bounds_ignore_native_missingness_and_are_optimistic": True,
            "recipe_eligibility_does_not_make_a_partial_window_equal_to_full_raw_truth": True,
            "partial_history_probabilistic_estimation_is_not_ruled_out": True,
            "always_sensing_local_history_would_change_sensing_budget_to_reporting_budget": True,
            "no_new_dataset_access_fit_evaluation_or_hardware": True,
        },
        "next_action": "Freeze_a_causal_partial_history_estimation_task_with_matched_static_periodic_controls_and_explicit_warmup_before_any_new_policy_training",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and verify the existing derived artifact without overwriting it")
    args = parser.parse_args()
    payloads = {name: path.read_bytes() for name, path in (("factorial", FACTORIAL), ("profile", PROFILE))}
    expected = {"factorial": "266a8b9d2c8871a40427690cd6cace3dd219152c21a2a4867f6052a81dc2ec2e",
                "profile": "9b055690a68f63f350c9bd4ecd921bac93c133d2a924ca72d46d77a18b12d741"}
    if any(hashlib.sha256(payload).hexdigest() != expected[name] for name, payload in payloads.items()):
        raise ValueError("timing audit parent identity changed")
    config = yaml.safe_load((ROOT / "configs/tasks/epa_aqs_pm25_pollution_event_profile.yaml").read_text())
    recipe = config["labels"]["who_24h_spatial_exceedance"]
    profile = json.loads(payloads["profile"])
    if hashlib.sha256((ROOT / "configs/tasks/epa_aqs_pm25_pollution_event_profile.yaml").read_bytes()).hexdigest() != profile["config_sha256"]:
        raise ValueError("timing audit label recipe differs from the indexed profile")
    report = timing_audit(json.loads(payloads["factorial"]), profile,
        window=int(recipe["trailing_window_hours"]), minimum_observed=int(recipe["minimum_observed_hours"]),
        attempts=4, sentinels=2)
    report["source_artifacts"] = {name: {"path": str(path.relative_to(ROOT)), "sha256": expected[name]}
                                for name, path in (("factorial", FACTORIAL), ("profile", PROFILE))}
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if any(path.is_symlink() for path in (OUTPUT, *OUTPUT.parents)):
        raise ValueError("unsafe timing audit output path")
    if args.check:
        if OUTPUT.read_text() != encoded:
            raise ValueError("existing timing audit differs from recomputed report")
    else:
        with OUTPUT.open("x") as stream:
            stream.write(encoded)
    print(json.dumps({"output": str(OUTPUT), "decision": report["decision"],
                      "fields": len(report["rows"]), "recomputed_match": args.check}))


if __name__ == "__main__":
    main()
