#!/usr/bin/env python3
"""Run the privileged same-tape Task-B current-fault-label opportunity diagnostic."""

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
from autorole.data.p1r_task_b_oracle import run_p1r_task_b_fault_oracle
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
        raise ValueError(f"refusing to write empty oracle table {path}")
    plain = [_plain(row) for row in rows]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plain[0]))
        writer.writeheader()
        writer.writerows(plain)


def run(data_root: Path, destination: Path) -> dict[str, Any]:
    launch_head, launch_status = LAUNCH_STATE
    if launch_status:
        raise RuntimeError(f"Task-B oracle requires a clean launch tree: {launch_status}")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed after oracle launch")
    task = load_task_spec(TASK)
    datasets = {
        "intel_lab": load_intel_dataset(data_root),
        "freiburg_weather": load_freiburg_weather_dataset(data_root),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed before oracle compute")
    result = run_p1r_task_b_fault_oracle(datasets, task.budgets)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed during oracle compute")
    destination.mkdir(parents=False, exist_ok=False)
    _csv(destination / "comparisons.csv", result.comparisons)
    _csv(destination / "arm_summaries.csv", result.arm_summaries)
    _csv(destination / "fault_interval_results.csv", result.interval_rows)
    _json(destination / "audit.json", result.audit)
    _json(
        destination / "result.json",
        {
            "schema": "autorole.p1r_task_b_fault_label_oracle",
            "schema_version": 1,
            "decision": result.decision,
            "comparisons": result.comparisons,
            "audit": result.audit,
            "git_head": launch_head,
            "git_status_short": list(launch_status),
            "repository_state_verified_before_and_after": True,
            "test_partition_opened": False,
            "training": False,
            "fresh_evaluation": False,
            "hardware": False,
        },
    )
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
                    "diagnostic": "privileged_current_fault_label_avoidance",
                    "admission_eligible": False,
                    "writes_output": False,
                    "test_partition_opened": False,
                    "training": False,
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
