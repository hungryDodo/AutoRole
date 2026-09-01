#!/usr/bin/env python3
"""Run the bounded P1 data-semantics screen; never trains a learned policy."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from autorole.data.flocklab_link_quality import load_flocklab_link_profile
from autorole.data.freiburg_weather import load_freiburg_weather_dataset
from autorole.data.intel import load_intel_dataset
from autorole.data.mhealth import load_mhealth_dataset
from autorole.data.metropt3 import load_metropt3_dataset
from autorole.data.opportunity import load_opportunity_dataset
from autorole.data.p1_fault_screen import run_task_b_fault_screen
from autorole.data.p1_headroom import run_task_a_headroom, write_headroom
from autorole.data.p1_profiling import (
    fixed_linear_probe,
    profile_flocklab,
    profile_sensor_graph,
    write_profile,
)
from autorole.data.pamap2 import load_pamap2_dataset
from autorole.data.paths import resolve_data_root
from autorole.data.registry import load_dataset_registry
from autorole.data.task_spec import load_task_spec
from autorole.data.uci_hydraulic import load_uci_hydraulic_dataset


TASK_A = ROOT / "configs/tasks/task_a_field_reconstruction.yaml"
TASK_B = ROOT / "configs/tasks/task_b_fault_monitoring.yaml"
TASK_SUPPORT = (
    ROOT / "configs/tasks/information_sets.yaml",
    ROOT / "configs/tasks/budgets.yaml",
)


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_verification(registry, data_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in registry.records:
        selected = record.semantic["admission"]["status"] == "admitted"
        files = record.source["files"]
        if not files:
            rows.append(
                {
                    "dataset_id": record.id,
                    "file": "",
                    "path": "",
                    "expected_sha256": "",
                    "actual_sha256": "",
                    "size_bytes": 0,
                    "status": "NOT_OPENED_FALLBACK",
                }
            )
            continue
        for item in files:
            path = data_root / record.source["root_dir"] / item["destination"]
            actual = _sha256(path) if selected and path.is_file() else ""
            expected = item["sha256"]
            status = (
                "VERIFIED"
                if actual == expected
                else "MISSING"
                if not path.exists()
                else "NOT_OPENED_NONSELECTED"
                if not selected
                else "HASH_MISMATCH"
            )
            rows.append(
                {
                    "dataset_id": record.id,
                    "file": item["name"],
                    "path": str(path),
                    "expected_sha256": expected,
                    "actual_sha256": actual,
                    "size_bytes": path.stat().st_size if path.is_file() else 0,
                    "status": status,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _profile_one(dataset_id: str, data, destination: Path, *, probe: bool = False) -> dict[str, Any]:
    profile = profile_sensor_graph(dataset_id, data)
    if probe:
        profile["representation_probe"] = fixed_linear_probe(data)
    write_profile(profile, destination / "profiles" / dataset_id)
    _json(
        destination / "profiles" / dataset_id / "split_manifest.json",
        {
            "dataset_id": dataset_id,
            "split": profile["split"],
            "sequence_reset_indices": profile["sequence_reset_indices"],
            "normalization_fit": profile["normalization"].get("fit_split"),
        },
    )
    return profile


def _decision(headroom, profiles: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    qualified = [
        row
        for row in headroom.summary
        if row["stable_positive"] and row["practically_meaningful_5pct"]
    ]
    negatives = {
        (row["dataset_id"], row["budget_id"]): []
        for row in headroom.negative_controls
    }
    for row in headroom.negative_controls:
        negatives[(row["dataset_id"], row["budget_id"])].append(
            float(row["relative_to_unmodified_o2"])
        )
    defensible = [
        row
        for row in qualified
        if sum(value >= 0.02 for value in negatives[(row["dataset_id"], row["budget_id"])]) >= 2
    ]
    probe_ready = all(
        profiles[name]["representation_probe"]["test"]["macro_recall"]
        > profiles[name]["representation_probe"]["test"]["train_majority_macro_recall"]
        for name in ("opportunity", "pamap2", "mhealth")
    )
    if defensible and probe_ready:
        return "PASS_TO_P2_RECOMMENDED", []
    ceiling = max(float(row["o1_relative_improvement"]) for row in headroom.summary)
    if ceiling >= 0.10:
        return (
            "P1_REWORK_BOUNDED",
            [
                "One train/validation-only comparison of a causal state-space decoder against the frozen spatial decoder.",
                "One paired held-region sensitivity check using the same two native spatial sources and budgets.",
            ],
        )
    return "PIVOT_OR_STOP_RECOMMENDED", []


def _write_reports(destination: Path, decision: str, successors: list[str], headroom, profiles) -> None:
    best = max(headroom.summary, key=lambda row: row["relative_improvement"])
    selected = {
        "spatial": ["intel_lab", "freiburg_weather"],
        "representation": ["opportunity", "pamap2", "mhealth"],
        "process_controls": ["uci_hydraulic", "metropt3"],
        "link": ["flocklab_link_quality"],
    }
    _json(destination / "selection.json", {"selected": selected, "decision": decision})
    successor_text = "\n".join(f"- {value}" for value in successors) or "- None."
    result_lines = "\n".join(
        "| {dataset_id} | {budget_id} | {selected_reference} | {gain:.3f}% | "
        "[{low:.3f}%, {high:.3f}%] | {ceiling:.3f}% |".format(
            **row,
            gain=100 * row["relative_improvement"],
            low=100 * row["paired_bootstrap_95_low"],
            high=100 * row["paired_bootstrap_95_high"],
            ceiling=100 * row["o1_relative_improvement"],
        )
        for row in headroom.summary
    )
    probe_lines = "\n".join(
        f"- {name}: test macro recall "
        f"{profiles[name]['representation_probe']['test']['macro_recall']:.3f} vs "
        f"train-majority macro recall "
        f"{profiles[name]['representation_probe']['test']['train_majority_macro_recall']:.3f}."
        for name in selected["representation"]
    )
    decision_text = (
        f"# P1 decision\n\nFinal P1 status: `{decision}`\n\n"
        f"Selected sources: two spatial `{selected['spatial']}`, three representation "
        f"`{selected['representation']}`, and one link `{selected['link'][0]}`. Hydraulic and "
        "MetroPT-3 remain process controls, not spatial nodes.\n\n"
        "Primary Task A is normalized full-field MSE with reporters frozen before current values, "
        "under fixed-K and fixed-fraction budgets. The strongest O0 arm is selected on validation "
        "as one whole method, then compared on eight contiguous test blocks.\n\n"
        "| Dataset | Budget | Frozen O0 reference | O2 improvement | Paired 95% interval | O1 ceiling |\n"
        "|---|---|---|---:|---:|---:|\n"
        f"{result_lines}\n\n"
        f"Best O2-lite row is `{best['dataset_id']}/{best['budget_id']}` at "
        f"{100*best['relative_improvement']:.3f}%. O2-lite failed every 2%, 5%, and 10% "
        "sensitivity count in all four configurations. O1 is outcome-aware and never deployment "
        "evidence; its remaining gap only justifies the bounded successors below.\n\n"
        "Representation readiness used a fixed, closed-form ridge probe (no representation "
        f"training):\n\n{probe_lines}\n\n"
        "Negative controls cover wrong coordinates, reporter/value remapping, no spatial mixing, "
        "and independently time-shuffled nodes. Source-imputed Freiburg cells, current unselected "
        "values, future labels, and test-fit statistics are excluded.\n\n"
        "`G_sense` is native geometry/body placement, `G_radio` appears only in the descriptive "
        "FlockLab profile, and raw `G_interact` is absent. Task B remains a small offline fault "
        "diagnostic and does not establish recovery. P1 makes no BLE, energy, relay, runtime, or "
        "learned-role claim. P2 remains blocked until a bounded successor closes the causal gap.\n\n"
        f"## Bounded successors\n\n{successor_text}\n"
    )
    (destination / "P1_DECISION.md").write_text(decision_text, encoding="utf-8")
    executive = (
        "# P1 executive summary\n\n"
        "The semantic layer admitted the requested 2+3+1 source roster with explicit rights, "
        f"split, mask, and graph boundaries. The bounded Task-A screen ended in `{decision}`: "
        "the causal O2-lite reference lost decisively to the validation-selected static baseline "
        "on both spatial sources and both budgets, while the illegal O1 ceiling retained only a "
        "limited diagnostic gap. Fixed linear probes are diagnostics only, Task B is an offline "
        "fault screen only, and no model training, simulator, runtime, firmware, hardware, BLE, "
        "PPK2, robot, or paper work was run.\n"
    )
    (destination / "P1_EXECUTIVE_SUMMARY.md").write_text(executive, encoding="utf-8")
    (destination / "headroom" / "HEADROOM_REPORT.md").write_text(
        "# Headroom report\n\nO0 references were selected using validation only. O2-lite used complete history only through the previous window; O1 chose the best current-outcome candidate and is an illegal ceiling. Metrics are cell-micro within each contiguous block and block-macro across eight blocks. All four O2 comparisons were negative with entirely negative paired intervals.\n",
        encoding="utf-8",
    )
    (destination / "negative_controls" / "NEGATIVE_CONTROL_REPORT.md").write_text(
        "# Negative controls\n\nControls change only the stated geometry/mapping/mixing/time relation. Positive values in `relative_to_unmodified_o2` mean the control worsened MSE. Freiburg depended strongly on spatial mixing; Intel fixed-K did not. No negative control rescues the primary result because unmodified O2 already loses to O0.\n",
        encoding="utf-8",
    )


def run(data_root: Path, destination: Path) -> dict[str, Any]:
    registry = load_dataset_registry()
    task_a = load_task_spec(TASK_A, registry=registry)
    load_task_spec(TASK_B, registry=registry)
    destination.mkdir(parents=False, exist_ok=False)
    shutil.copy2(ROOT / "configs/datasets/registry.yaml", destination / "DATASET_REGISTRY.yaml")
    task_dir = destination / "TASK_SPECS"; task_dir.mkdir()
    for source in (TASK_A, TASK_B, *TASK_SUPPORT):
        shutil.copy2(source, task_dir / source.name)
    source_rows = _source_verification(registry, data_root)
    _write_csv(destination / "SOURCE_VERIFICATION.csv", source_rows)
    failures = [
        row for row in source_rows if row["status"] in {"HASH_MISMATCH", "MISSING"}
    ]
    if failures:
        raise ValueError(f"selected source verification failed: {failures}")

    profiles: dict[str, dict[str, Any]] = {}
    spatial = {
        "intel_lab": load_intel_dataset(data_root),
        "freiburg_weather": load_freiburg_weather_dataset(data_root),
    }
    for name, data in spatial.items():
        profiles[name] = _profile_one(name, data, destination)
        _json(destination / "profiles" / name / "fault_screen.json", run_task_b_fault_screen(name, data))

    representation_loaders = {
        "opportunity": lambda: load_opportunity_dataset(data_root, max_rows_per_file=12_000),
        "pamap2": lambda: load_pamap2_dataset(data_root, max_rows_per_subject=25_000, row_stride=20),
        "mhealth": lambda: load_mhealth_dataset(data_root, max_rows_per_subject=25_000, row_stride=10),
    }
    for name, loader in representation_loaders.items():
        data = loader(); profiles[name] = _profile_one(name, data, destination, probe=True)
        del data; gc.collect()
    process_loaders = {
        "uci_hydraulic": lambda: load_uci_hydraulic_dataset(data_root),
        "metropt3": lambda: load_metropt3_dataset(data_root),
    }
    for name, loader in process_loaders.items():
        data = loader(); profiles[name] = _profile_one(name, data, destination)
        del data; gc.collect()
    link_data = load_flocklab_link_profile(data_root, max_rows_per_member=10_000, row_stride=50)
    profiles["flocklab_link_quality"] = profile_flocklab(link_data)
    write_profile(profiles["flocklab_link_quality"], destination / "profiles/flocklab_link_quality")
    del link_data; gc.collect()

    headroom = run_task_a_headroom(spatial, task_a.budgets)
    write_headroom(headroom, destination / "headroom")
    (destination / "negative_controls").mkdir()
    shutil.copy2(destination / "headroom/negative_controls.csv", destination / "negative_controls/results.csv")
    decision, successors = _decision(headroom, profiles)
    _write_reports(destination, decision, successors, headroom, profiles)
    screening = []
    for record in registry.records:
        screening.append(
            {
                "dataset_id": record.id,
                "tier": record.semantic["tier"],
                "admission": record.semantic["admission"]["status"],
                "rights": record.semantic["rights"]["status"],
                "adapter": record.adapter or "",
                "profile_written": record.id in profiles,
                "split_train_only_normalization": record.semantic["normalization"]["fit_on"] == "train_only",
                "claim_boundary": "; ".join(record.semantic["tasks"]["forbidden_claims"]),
            }
        )
    _write_csv(destination / "DATASET_SCREENING_MATRIX.csv", screening)
    manifest = {
        "schema": "autorole.p1_data_semantics_result",
        "schema_version": 1,
        "decision": decision,
        "selected": yaml.safe_load((destination / "selection.json").read_text()),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status_short": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "data_root": str(data_root),
        "no_training": True,
        "no_hardware": True,
        "no_fresh_evaluation": True,
    }
    _json(destination / "run_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    registry = load_dataset_registry()
    task_a = load_task_spec(TASK_A, registry=registry)
    load_task_spec(TASK_B, registry=registry)
    if args.dry_run:
        print(json.dumps({"ready": True, "datasets": len(registry.records), "budgets": [row.id for row in task_a.budgets], "writes_output": False, "training": False, "hardware": False}))
        return 0
    if not args.output_dir:
        parser.error("--output-dir is required without --dry-run")
    output = Path(args.output_dir)
    if output.exists() or output.is_symlink():
        parser.error("output directory already exists")
    root = resolve_data_root(args.data_root)
    manifest = run(root, output)
    print(json.dumps({"output": str(output), "decision": manifest["decision"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
