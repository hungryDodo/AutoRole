"""Compact reporting and Pareto aggregation for replay PPO experiments."""

from __future__ import annotations

from statistics import fmean, pstdev


def compact_replay_evaluation(evaluation: dict) -> dict:
    """Remove repeated per-episode provenance already retained in the manifest."""

    return {
        key: value
        for key, value in evaluation.items()
        if key not in {"run_ids", "source_windows"}
    }


def compact_replay_schedule_manifest(manifest: dict) -> dict:
    """Retain deterministic schedule lineage without embedding every episode."""

    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("replay schedule manifest has no episodes to compact")
    schedule_hash = manifest.get("sha256")
    if not isinstance(schedule_hash, str) or len(schedule_hash) != 64:
        raise ValueError("replay schedule manifest has no SHA-256 contract")
    return {
        **{key: value for key, value in manifest.items() if key != "episodes"},
        "episode_count": len(episodes),
        "episode_storage": "regenerate_from_contract_and_verify_sha256",
    }


def compact_replay_report(
    report: dict, *, source: str, source_sha256: str
) -> dict:
    """Remove embedded episodes from single or paired replay schedules."""

    output = dict(report)
    removed_episodes = False

    def compact_manifest(manifest: object, label: str) -> dict:
        nonlocal removed_episodes
        if not isinstance(manifest, dict):
            raise ValueError(f"{label} is not a manifest")
        if "episodes" in manifest:
            removed_episodes = True
            return compact_replay_schedule_manifest(manifest)
        if manifest.get("episode_storage") == (
            "regenerate_from_contract_and_verify_sha256"
        ):
            return manifest
        raise ValueError(f"{label} is neither full nor compact")

    schedules = report.get("paired_schedules")
    schedule = report.get("schedule")
    if schedules is None and schedule is None:
        raise ValueError("report has no replay schedule")
    if schedules is not None:
        if not isinstance(schedules, dict) or not schedules:
            raise ValueError("paired replay schedules are not a non-empty mapping")
        compacted = {}
        for seed, phases in schedules.items():
            if not isinstance(phases, dict):
                raise ValueError(f"schedule {seed} is not a phase mapping")
            compacted[seed] = {
                phase: compact_manifest(manifest, f"schedule {seed}/{phase}")
                for phase, manifest in phases.items()
            }
        output["paired_schedules"] = compacted
    if schedule is not None:
        output["schedule"] = compact_manifest(schedule, "schedule")
    if not removed_episodes:
        return report
    if not isinstance(source_sha256, str) or len(source_sha256) != 64:
        raise ValueError("source report SHA-256 is invalid")
    return {
        **output,
        "compaction": {
            "schema": "autorole.replay-report-compaction.v1",
            "source": str(source),
            "source_sha256": source_sha256,
            "removed": "embedded_schedule_episodes_only",
        },
    }


def _summary(values) -> dict[str, float]:
    selected = [float(value) for value in values]
    return {"mean": fmean(selected), "std": pstdev(selected)}


def aggregate_replay_runs(
    results: list[dict], *, quality_metric: str = "auprc"
) -> dict:
    """Aggregate paired seeds and retain a quality/resource Pareto set."""

    groups: dict[tuple[str, float], list[dict]] = {}
    for result in results:
        key = (result["method"], result["resource_coefficient"])
        groups.setdefault(key, []).append(result)
    rows = []
    for (method, coefficient), runs in sorted(groups.items()):
        final = [run["final_evaluation"] for run in runs]
        initial = [run["initial_evaluation"] for run in runs]
        row = {
            "method": method,
            "resource_coefficient": coefficient,
            "seeds": [run["seed"] for run in runs],
            "mean_reward": _summary(item["mean_reward"] for item in final),
            "reward_change": _summary(
                end["mean_reward"] - start["mean_reward"]
                for start, end in zip(initial, final)
            ),
            "auprc": _summary(item["auprc"] for item in final),
            "selective_auprc": _summary(
                item["selective_auprc"] for item in final
            ),
            "coverage_adjusted_auprc": _summary(
                item["coverage_adjusted_auprc"] for item in final
            ),
            "task_active_rate": _summary(
                item["task_active_rate"] for item in final
            ),
            "resource_utilization": _summary(
                item["mean_resource_utilization"] for item in final
            ),
            "realized_energy_uj": _summary(
                item["mean_realized_energy_uj"] for item in final
            ),
            "mean_payload_elements": _summary(
                item["mean_payload_elements"] for item in final
            ),
            "mean_attempted_hops": _summary(
                item["mean_attempted_hops"] for item in final
            ),
            "mean_attempted_hop_payload_elements": _summary(
                item["mean_attempted_hop_payload_elements"] for item in final
            ),
        }
        for metric in (
            "held_auprc",
            "selective_held_auprc",
            "coverage_adjusted_held_auprc",
            "held_task_active_rate",
        ):
            if all(metric in item for item in final):
                row[metric] = _summary(item[metric] for item in final)
        intervention_names = sorted(runs[0]["interventions"])
        if intervention_names:
            row["intervention_reward_change"] = {
                name: _summary(
                    run["interventions"][name]["mean_reward"]
                    - run["final_evaluation"]["mean_reward"]
                    for run in runs
                )
                for name in intervention_names
            }
        rows.append(row)

    pareto = []
    for candidate in rows:
        quality = candidate[quality_metric]["mean"]
        resource = candidate["resource_utilization"]["mean"]
        dominated = any(
            other[quality_metric]["mean"] >= quality
            and other["resource_utilization"]["mean"] <= resource
            and (
                other[quality_metric]["mean"] > quality
                or other["resource_utilization"]["mean"] < resource
            )
            for other in rows
        )
        if not dominated:
            pareto.append(
                {
                    "method": candidate["method"],
                    "resource_coefficient": candidate["resource_coefficient"],
                    "quality_metric": quality_metric,
                    "quality_mean": quality,
                    "resource_utilization_mean": resource,
                }
            )
    return {
        "selection_quality_metric": quality_metric,
        "groups": rows,
        "exploratory_pareto": pareto,
    }


__all__ = [
    "aggregate_replay_runs",
    "compact_replay_evaluation",
    "compact_replay_report",
    "compact_replay_schedule_manifest",
]
