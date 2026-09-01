#!/usr/bin/env python3
"""Run the bounded validation-only P1R persistent-fault recovery pilot."""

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
from autorole.data.p1r_task_b import P1RTaskBRun, run_p1r_task_b_validation
from autorole.data.paths import resolve_data_root
from autorole.data.task_spec import load_task_spec


TASK = ROOT / "configs/tasks/task_b_fault_monitoring.yaml"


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
    path.write_text(
        json.dumps(_plain(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _csv(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty Task-B table {path}")
    plain = [_plain(row) for row in rows]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plain[0]))
        writer.writeheader()
        writer.writerows(plain)


def _report(destination: Path, result: P1RTaskBRun) -> None:
    lines = []
    for row in result.comparisons:
        lines.append(
            "| {dataset_id} | {comparison} | {reference} | {candidate} | "
            "{gain:.3f}% | [{low:.3f}%, {high:.3f}%] | {recovery} | {passed} |".format(
                **row,
                gain=100.0 * row["relative_improvement"],
                low=100.0 * row["paired_bootstrap_95_low"],
                high=100.0 * row["paired_bootstrap_95_high"],
                recovery=row["recovery_noninferior"],
                passed=row["passes_validation_gate"],
            )
        )
    text = (
        "# P1R Task-B persistent-fault validation\n\n"
        f"Decision: `{result.decision}`. This is validation route selection, not fresh or "
        "confirmatory evidence.\n\n"
        "All arms use the same K=4 sensing-attempt budget and arm-independent fault tapes. "
        "The policy sees only train-fitted state and previously selected samples; clean values, "
        "fault labels, and unselected current values remain evaluator-only.\n\n"
        "| Dataset | Comparison | Reference | Candidate | Full-field gain | Paired 95% interval | Recovery noninferior | Gate |\n"
        "|---|---|---|---|---:|---:|---:|---:|\n"
        + "\n".join(lines)
        + "\n"
    )
    (destination / "P1R_TASK_B_REPORT.md").write_text(text, encoding="utf-8")


def run(data_root: Path, destination: Path) -> dict[str, Any]:
    launch_head, launch_status = LAUNCH_STATE
    if launch_status:
        raise RuntimeError(f"Task-B actual requires a clean launch tree: {launch_status}")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed after Task-B process launch")
    task = load_task_spec(TASK)
    datasets = {
        "intel_lab": load_intel_dataset(data_root),
        "freiburg_weather": load_freiburg_weather_dataset(data_root),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed before Task-B compute")
    result = run_p1r_task_b_validation(datasets, task.budgets)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed during Task-B compute")
    destination.mkdir(parents=False, exist_ok=False)
    _csv(destination / "arm_summaries.csv", result.arm_summaries)
    _csv(destination / "per_block_results.csv", result.per_block)
    _csv(destination / "fault_interval_results.csv", result.interval_rows)
    _csv(destination / "comparisons.csv", result.comparisons)
    _json(destination / "tune_selection.json", result.tune_selection)
    _json(destination / "audit.json", result.audit)
    _json(
        destination / "result.json",
        {
            "schema": "autorole.p1r_task_b_fault_recovery_validation",
            "schema_version": 1,
            "decision": result.decision,
            "comparisons": result.comparisons,
            "tune_selection": result.tune_selection,
            "audit": result.audit,
            "git_head": launch_head,
            "git_status_short": list(launch_status),
            "repository_state_verified_before_and_after": True,
            "data_root": str(data_root),
            "test_partition_opened": False,
            "training": False,
            "fresh_evaluation": False,
            "hardware": False,
        },
    )
    _report(destination, result)
    return {"decision": result.decision, "output": str(destination)}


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
                    "budget": "fixed_k_4",
                    "evaluation_partition": "validation_tune_then_disjoint_pilot",
                    "writes_output": False,
                    "training": False,
                    "fresh_evaluation": False,
                    "hardware": False,
                }
            )
        )
        return 0
    if not args.output_dir:
        parser.error("--output-dir is required without --dry-run")
    destination = Path(args.output_dir)
    if destination.exists() or destination.is_symlink():
        parser.error("output directory already exists")
    print(json.dumps(run(resolve_data_root(args.data_root), destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
