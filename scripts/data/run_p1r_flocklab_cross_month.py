#!/usr/bin/env python3
"""Run one July-frozen, no-retune later-month FlockLab feedback evaluation."""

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
TASK = ROOT / "configs/tasks/flocklab_cross_month.yaml"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        text=True,
    ).splitlines())
    return head, status


LAUNCH_STATE = _repository_state()

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.flocklab_sky_trace import (
    JULY_OCTOBER_COMMON_NODE_IDS,
    JULY_SPEC,
    NOVEMBER_SPEC,
    OCTOBER_SPEC,
    load_flocklab_sky_trace,
)
from autorole.data.p1r_flocklab_cross_month import (
    load_cross_month_config,
    run_cross_month_evaluation,
)
from autorole.data.paths import resolve_data_root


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


def _csv(path: Path, rows: tuple[dict[str, object], ...]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty FlockLab table {path}")
    plain = [_plain(row) for row in rows]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plain[0]))
        writer.writeheader()
        writer.writerows(plain)


def _report(destination: Path, result: Any) -> None:
    metrics = result.gate["metrics"]
    arms = result.evaluation
    month = result.audit["evaluation_source"]["month"]
    lines = [
        f"# FlockLab {month} cross-month pilot",
        "",
        f"Decision: `{result.decision}`.",
        "",
        "The selected-route rule and all hyperparameters come from the indexed July development "
        f"result. {month} supplies no fit or tune values. The common 24-node roster is determined "
        "from source structure, and its incomplete snapshot is excluded before scoring.",
        "",
        "| Arm | Mean expected two-hop loss | Admission eligible |",
        "|---|---:|---|",
    ]
    for name, row in arms.items():
        lines.append(f"| {name} | {row['mean_loss']:.6f} | {row['admission_eligible']} |")
    lines.extend([
        "",
        f"Candidate improvement over frozen `{metrics['reference_name']}`: "
        f"{100 * metrics['reference_improvement']:.3f}% "
        f"(paired block 95% interval {100 * metrics['paired_block_95_low']:.3f}% to "
        f"{100 * metrics['paired_block_95_high']:.3f}%).",
        "",
        "All matched arms use equal modeled task packets, block ACKs, and route commands. These "
        "are expected-link calculations from real PRR snapshots, not actual routed packets, BLE, "
        "latency, energy, or hardware evidence. Full-matrix prior/current arms are privileged, "
        "unaccounted diagnostics and cannot pass admission.",
        "",
    ])
    (destination / "P1R_FLOCKLAB_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(
    data_root: Path, destination: Path, task_path: Path = TASK
) -> dict[str, object]:
    launch_head, launch_status = LAUNCH_STATE
    if launch_status:
        raise RuntimeError(f"FlockLab actual requires a clean launch tree: {launch_status}")
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed after FlockLab launch")
    config = load_cross_month_config(task_path)
    july = load_flocklab_sky_trace(
        data_root, JULY_SPEC, JULY_OCTOBER_COMMON_NODE_IDS, expected_retained_tests=223
    )
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed before evaluation access")
    spec = {"2019-10": OCTOBER_SPEC, "2019-11": NOVEMBER_SPEC}[config.evaluation_month]
    evaluation_trace = load_flocklab_sky_trace(
        data_root, spec, JULY_OCTOBER_COMMON_NODE_IDS,
        expected_retained_tests=config.evaluation_tests,
    )
    result = run_cross_month_evaluation(july, evaluation_trace, config)
    if _repository_state() != LAUNCH_STATE:
        raise RuntimeError("repository state changed during FlockLab evaluation")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=False, exist_ok=False)
    _csv(destination / "per_test_results.csv", result.per_test_rows)
    _csv(destination / "per_source_results.csv", result.per_source_rows)
    _csv(destination / "case_results.csv", result.case_rows)
    _json(destination / "recipe.json", result.recipe)
    _json(destination / "audit.json", result.audit)
    _json(
        destination / "result.json",
        {
            "schema": "autorole.p1r_flocklab_cross_month",
            "schema_version": 1,
            "decision": result.decision,
            "development": result.development,
            "evaluation": result.evaluation,
            "gate": result.gate,
            "git_head": launch_head,
            "git_status_short": list(launch_status),
            "repository_state_verified_before_and_after": True,
            "evaluation_month": config.evaluation_month,
            "evaluation_month_fit_or_tune": False,
            "training": False,
            "hardware": False,
        },
    )
    _report(destination, result)
    return {"decision": result.decision, "output": str(destination)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--config", type=Path, default=TASK)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_cross_month_config(args.config)
    if args.dry_run:
        print(json.dumps({
            "ready": True,
            "development_month": "2019-07",
            "evaluation_month": config.evaluation_month,
            "evaluation_tests": config.evaluation_tests,
            "common_nodes": len(JULY_OCTOBER_COMMON_NODE_IDS),
            "candidate_pool_size": config.candidate_pool_size,
            "evaluation_month_fit_or_tune": False,
            "writes_output": False,
            "training": False,
            "hardware": False,
        }, sort_keys=True))
        return 0
    if not args.output_dir:
        parser.error("--output-dir is required without --dry-run")
    destination = Path(args.output_dir)
    if destination.exists() or destination.is_symlink():
        parser.error("output directory already exists")
    print(json.dumps(
        run(resolve_data_root(args.data_root), destination, args.config), sort_keys=True
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
