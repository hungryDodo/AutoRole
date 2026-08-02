"""Contract checks and summaries for causal neighbor-recovery fine-tuning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil
from statistics import fmean, pstdev

from autorole.train.replay_evaluation import REPLAY_EVALUATION_PROTOCOL


SUMMARY_SCHEMA = "autorole.neighbor-recovery-summary.v1"
FINE_TUNE_STAGE = "neighbor_recovery_finetune"


def _summary(values: Sequence[float]) -> dict[str, float]:
    numbers = [float(value) for value in values]
    return {
        "mean": fmean(numbers),
        "std": pstdev(numbers),
        "min": min(numbers),
        "max": max(numbers),
    }


def _metric(report: Mapping, name: str) -> float:
    evaluation = report.get("evaluation")
    if not isinstance(evaluation, Mapping) or name not in evaluation:
        raise ValueError(f"content report is missing evaluation metric {name}")
    value = float(evaluation[name])
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"content report metric {name} is outside [0, 1]")
    return value


def _validate_common(report: Mapping, *, label: str) -> None:
    if report.get("split") != "val":
        raise ValueError(f"{label} must use the validation split")
    if report.get("paper_eligible") is not False:
        raise ValueError(f"{label} must retain its exploratory claim boundary")
    if report.get("intervention") != "all_on_gates":
        raise ValueError(f"{label} is not a dense all-on content evaluation")
    if report.get("model_selection_metric") != "held_system_auprc":
        raise ValueError(f"{label} does not select on held-node system AUPRC")
    if report.get("replay_evaluation_protocol") != REPLAY_EVALUATION_PROTOCOL:
        raise ValueError(f"{label} uses a stale replay evaluation protocol")
    if report.get("claim_scope") != (
        "dense_all_on_causal_content_quality_not_role_or_energy"
    ):
        raise ValueError(f"{label} has an incompatible claim scope")
    if not isinstance(report.get("signal_holdout"), Mapping):
        raise ValueError(f"{label} has no signal-holdout contract")
    schedule = report.get("schedule")
    if not isinstance(schedule, Mapping) or not isinstance(schedule.get("sha256"), str):
        raise ValueError(f"{label} has no replay schedule hash")


def _causal_upper_bound(probe: Mapping, *, fingerprint: str, fraction: float) -> float:
    if (
        probe.get("schema") != "autorole.neighbor-signal-holdout.v1"
        or probe.get("split") != "val"
        or probe.get("held_out_test_consulted") is not False
        or probe.get("processed_fingerprint") != fingerprint
    ):
        raise ValueError("neighbor probe has an incompatible data or split contract")
    matches = [
        row
        for row in probe.get("aggregates", ())
        if abs(float(row.get("fraction", -1.0)) - fraction) < 1e-12
    ]
    if len(matches) != 1:
        raise ValueError("neighbor probe has no unique matching holdout fraction")
    value = float(matches[0]["causal_one_hop_auprc"]["mean"])
    if not 0.0 <= value <= 1.0:
        raise ValueError("neighbor probe causal AUPRC is outside [0, 1]")
    return value


def summarize_neighbor_recovery(
    baseline: tuple[str, Mapping],
    candidates: Sequence[tuple[str, Mapping, Mapping]],
    probe: Mapping,
) -> dict:
    """Validate paired content reports and decide on a bounded CTDE reconnect."""

    baseline_path, baseline_report = baseline
    _validate_common(baseline_report, label="baseline")
    if baseline_report.get("checkpoint_stage") != "student":
        raise ValueError("neighbor-recovery baseline must be a student checkpoint")
    if not candidates:
        raise ValueError("at least one neighbor-recovery candidate is required")
    fingerprint = str(baseline_report.get("processed_fingerprint"))
    baseline_checkpoint_sha = str(baseline_report.get("checkpoint_sha256"))
    schedule_sha = str(baseline_report["schedule"]["sha256"])
    holdout = dict(baseline_report["signal_holdout"])
    baseline_all = _metric(baseline_report, "system_auprc")
    baseline_held = _metric(baseline_report, "system_held_auprc")
    rows = []
    seen_seeds: set[int] = set()
    seen_checkpoints: set[str] = set()
    for path, report, checkpoint in candidates:
        _validate_common(report, label=str(path))
        if report.get("checkpoint_stage") != FINE_TUNE_STAGE:
            raise ValueError("candidate is not a neighbor-recovery fine-tune")
        paired_fields = (
            "processed_fingerprint",
            "split",
            "episodes",
            "horizon",
            "seed",
            "selection_seed",
            "topology",
            "signal_holdout",
            "replay_evaluation_protocol",
        )
        if any(report.get(key) != baseline_report.get(key) for key in paired_fields):
            raise ValueError("candidate differs from the paired baseline protocol")
        if report["schedule"].get("sha256") != schedule_sha:
            raise ValueError("candidate differs from the paired baseline schedule")
        if checkpoint.get("stage") != FINE_TUNE_STAGE:
            raise ValueError("candidate checkpoint stage is incompatible")
        if checkpoint.get("data_fingerprint") != fingerprint:
            raise ValueError("candidate checkpoint uses different processed data")
        parent = checkpoint.get("initialization_parent")
        if (
            not isinstance(parent, Mapping)
            or parent.get("stage") != "student"
            or parent.get("checkpoint_sha256") != baseline_checkpoint_sha
        ):
            raise ValueError("candidate does not descend from the paired student baseline")
        seed = int(checkpoint.get("seed"))
        checkpoint_sha = str(report.get("checkpoint_sha256"))
        if seed in seen_seeds or checkpoint_sha in seen_checkpoints:
            raise ValueError("candidate seeds and checkpoint hashes must be unique")
        seen_seeds.add(seed)
        seen_checkpoints.add(checkpoint_sha)
        all_auprc = _metric(report, "system_auprc")
        held_auprc = _metric(report, "system_held_auprc")
        rows.append(
            {
                "path": str(path),
                "checkpoint": str(report.get("checkpoint")),
                "checkpoint_sha256": checkpoint_sha,
                "seed": seed,
                "system_auprc": all_auprc,
                "held_system_auprc": held_auprc,
                "held_system_auroc": _metric(report, "system_held_auroc"),
                "system_auprc_delta": all_auprc - baseline_all,
                "held_system_auprc_delta": held_auprc - baseline_held,
                "held_system_auprc_improved": held_auprc > baseline_held,
            }
        )
    upper = _causal_upper_bound(
        probe, fingerprint=fingerprint, fraction=float(holdout["fraction"])
    )
    held_values = [row["held_system_auprc"] for row in rows]
    held_mean = fmean(held_values)
    improved = sum(row["held_system_auprc_improved"] for row in rows)
    required = ceil(2 * len(rows) / 3)
    replicated = improved >= required and held_mean > baseline_held
    upper_gap = upper - baseline_held
    recovered_gap = 0.0 if upper_gap <= 0 else (held_mean - baseline_held) / upper_gap
    return {
        "schema": SUMMARY_SCHEMA,
        "split": "val",
        "held_out_test_consulted": False,
        "processed_fingerprint": fingerprint,
        "schedule_sha256": schedule_sha,
        "signal_holdout": holdout,
        "baseline": {
            "path": str(baseline_path),
            "checkpoint": str(baseline_report.get("checkpoint")),
            "checkpoint_sha256": baseline_checkpoint_sha,
            "system_auprc": baseline_all,
            "held_system_auprc": baseline_held,
        },
        "candidates": sorted(rows, key=lambda row: row["seed"]),
        "candidate_aggregate": {
            "runs": len(rows),
            "improved_runs": improved,
            "required_improved_runs": required,
            "system_auprc": _summary([row["system_auprc"] for row in rows]),
            "held_system_auprc": _summary(held_values),
            "held_system_auprc_delta_from_baseline": held_mean - baseline_held,
            "causal_raw_neighbor_upper_bound_auprc": upper,
            "gap_to_causal_raw_neighbor_upper_bound": upper - held_mean,
            "fraction_of_baseline_to_upper_gap_recovered": recovered_gap,
        },
        "decision": {
            "replicated_direction": replicated,
            "action": (
                "run_bounded_ctde_reconnect"
                if replicated
                else "stop_and_redesign_neighbor_recovery"
            ),
            "not_a_global_optimum_claim": True,
            "criterion": "mean_improves_and_at_least_two_thirds_of_seeds_improve",
        },
    }


__all__ = ["SUMMARY_SCHEMA", "summarize_neighbor_recovery"]
