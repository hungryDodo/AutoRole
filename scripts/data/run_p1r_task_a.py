#!/usr/bin/env python3
"""Run the validation-only P1R state-space and held-region Task-A pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    status = tuple(
        subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    )
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.freiburg_weather import load_freiburg_weather_dataset
from autorole.data.intel import load_intel_dataset
from autorole.data.p1r_task_a import P1RTaskARun, run_p1r_task_a_validation
from autorole.data.paths import resolve_data_root
from autorole.data.task_spec import load_task_spec


TASK = ROOT / "configs/tasks/task_a_field_reconstruction.yaml"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _csv(path: Path, rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty P1R table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = [_plain(row) for row in rows]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plain[0]))
        writer.writeheader()
        writer.writerows(plain)


def _decision(run: P1RTaskARun) -> tuple[str, list[dict[str, Any]]]:
    positive_main = [
        row
        for row in run.summary
        if row["paired_bootstrap_95_low"] > 0 and row["relative_improvement"] >= 0.02
    ]
    positive_held = [
        row
        for row in run.held_region_summary
        if row["paired_bootstrap_95_low"] > 0 and row["relative_improvement"] >= 0.02
    ]
    if positive_main:
        return "FREEZE_FRESH_TASK_A_BOUNDARY", positive_main
    held_datasets = {row["dataset_id"] for row in positive_held}
    if len(held_datasets) == 2:
        return "FREEZE_FRESH_HELD_REGION_BOUNDARY", positive_held
    return "PROMOTE_TASK_B_VALIDATION_PILOT", positive_held


def _write_report(destination: Path, run: P1RTaskARun, decision: str) -> None:
    lines = []
    for row in run.summary:
        lines.append(
            "| {dataset_id} | {budget_id} | {selected_reference} | {gain:.3f}% | "
            "[{low:.3f}%, {high:.3f}%] |".format(
                **row,
                gain=100 * row["relative_improvement"],
                low=100 * row["paired_bootstrap_95_low"],
                high=100 * row["paired_bootstrap_95_high"],
            )
        )
    report = (
        "# P1R Task-A validation pilot\n\n"
        f"Decision: `{decision}`. This is validation-only route selection, not confirmatory evidence.\n\n"
        "The old P1 result reproduced exactly. Audit found that old age reset on raw-cell existence "
        "and that t-1/t-2 could cross the evaluation split start. The corrected candidate fits a "
        "linear state/covariance on train only, selects before current samples by expected posterior "
        "trace reduction, and updates only from selected available values.\n\n"
        "| Dataset | Budget | Frozen whole O0 reference | Candidate improvement | Paired 95% interval |\n"
        "|---|---|---|---:|---:|\n"
        + "\n".join(lines)
        + "\n\nHeld-region rows exclude the target half-space from reporting and are reported separately. "
        "The sampled greedy action-space oracle is privileged and cannot enter a deployable claim.\n"
    )
    (destination / "P1R_TASK_A_REPORT.md").write_text(report, encoding="utf-8")


def run(data_root: Path, destination: Path) -> dict[str, Any]:
    launch_head, launch_status = LAUNCH_STATE
    if launch_status:
        raise RuntimeError(f"P1R actual requires a clean launch tree: {launch_status}")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed after P1R process launch")
    task = load_task_spec(TASK)
    datasets = {
        "intel_lab": load_intel_dataset(data_root),
        "freiburg_weather": load_freiburg_weather_dataset(data_root),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed before P1R compute")
    result = run_p1r_task_a_validation(datasets, task.budgets)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed during P1R compute")
    decision, positive = _decision(result)
    destination.mkdir(parents=False, exist_ok=False)
    _csv(destination / "per_block_results.csv", result.per_block)
    _csv(destination / "summary.csv", result.summary)
    _csv(destination / "held_region_summary.csv", result.held_region_summary)
    _json(destination / "oracle.json", result.oracle)
    _json(destination / "audit.json", result.audit)
    _json(
        destination / "result.json",
        {
            "schema": "autorole.p1r_task_a_validation",
            "schema_version": 1,
            "decision": decision,
            "positive_rows": positive,
            "summary": result.summary,
            "held_region_summary": result.held_region_summary,
            "oracle": result.oracle,
            "audit": result.audit,
            "git_head": launch_head,
            "git_status_short": list(launch_status),
            "repository_state_verified_before_and_after": True,
            "data_root": str(data_root),
            "test_partition_opened": False,
            "training": False,
            "fresh_evaluation": False,
        },
    )
    _write_report(destination, result, decision)
    return {"decision": decision, "output": str(destination)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    task = load_task_spec(TASK)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "ready": True,
                    "datasets": list(task.dataset_ids),
                    "budgets": [budget.id for budget in task.budgets],
                    "evaluation_partition": "validation_only",
                    "writes_output": False,
                    "training": False,
                    "fresh_evaluation": False,
                }
            )
        )
        return 0
    if not args.output_dir:
        parser.error("--output-dir is required without --dry-run")
    destination = Path(args.output_dir)
    if destination.exists() or destination.is_symlink():
        parser.error("output directory already exists")
    data_root = resolve_data_root(args.data_root)
    print(json.dumps(run(data_root, destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
