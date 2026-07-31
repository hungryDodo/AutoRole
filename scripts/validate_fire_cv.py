#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint


METHODS = ("teacher", "student", "autorole", "qat")
SUMMARY_METRICS = ("auprc", "auroc", "calibrated_f1")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required fire CV artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_summary(records: list[dict]) -> dict:
    output = {}
    for metric in SUMMARY_METRICS:
        values = [float(record[metric]) for record in records]
        output[metric] = {
            "values": values,
            "mean": fmean(values),
            "population_std": pstdev(values),
            "min": min(values),
            "max": max(values),
        }
    return output


def summarize_runs(
    run_root: Path,
    folds: list[dict],
    seed: int,
    task_prefix: str = "indoor_fire_cv_fold",
) -> dict:
    by_method = {}
    for method in METHODS:
        records = []
        for fold_record in folds:
            fold = int(fold_record["fold"])
            directory = run_root / f"{task_prefix}_{fold}" / method / f"seed_{seed}"
            manifest = _read_json(directory / "run_manifest.json")
            if manifest.get("data_fingerprint") != fold_record["processed_fingerprint"]:
                raise ValueError(f"fold {fold} {method} run uses a different data artifact")
            if manifest.get("run_kind") != "exploratory" or manifest.get("paper_eligible"):
                raise ValueError("the short fire CV summary only accepts exploratory runs")
            test = _read_json(directory / "evaluation.json")["test"]
            records.append(
                {
                    "fold": fold,
                    "steps": int(test["steps"]),
                    "truncated": bool(test["truncated"]),
                    **{metric: float(test[metric]) for metric in SUMMARY_METRICS},
                }
            )
        by_method[method] = {
            "fold_records": records,
            "aggregate": _metric_summary(records),
        }

    cross_records = []
    target_fingerprints = set()
    for fold_record in folds:
        fold = int(fold_record["fold"])
        path = (
            run_root
            / f"{task_prefix}_{fold}"
            / "qat"
            / f"seed_{seed}"
            / "cross_domain_industrial.json"
        )
        payload = _read_json(path)
        if payload.get("source_fingerprint") != fold_record["processed_fingerprint"]:
            raise ValueError(f"fold {fold} cross-domain result uses a different source")
        target_fingerprints.add(str(payload["target_fingerprint"]))
        test = payload["target"]["test"]
        cross_records.append(
            {
                "fold": fold,
                "steps": int(test["steps"]),
                "truncated": bool(test["truncated"]),
                "scope": payload["target_evaluation_scope"],
                **{metric: float(test[metric]) for metric in SUMMARY_METRICS},
            }
        )
    if len(target_fingerprints) != 1:
        raise ValueError("cross-domain folds do not share one target artifact")
    return {
        "kind": "fire_cv_exploratory_summary",
        "paper_eligible": False,
        "seed": int(seed),
        "within_domain": by_method,
        "industrial_zero_shot_qat": {
            "target_fingerprint": target_fingerprints.pop(),
            "fold_records": cross_records,
            "aggregate": _metric_summary(cross_records),
        },
    }


def validate_folds(paths: list[Path]) -> dict:
    if len(paths) != 3:
        raise ValueError("fire CV validation requires exactly three fold artifacts")
    records = []
    test_counts: dict[str, int] = {}
    common_contract: tuple | None = None
    for path in paths:
        data = load_sensor_graph(path, normalize=False)
        metadata = data.metadata
        if metadata.get("split_protocol") != "scenario_run_fold":
            raise ValueError(f"{path} is not a scenario-run fold")
        contract = (
            metadata.get("source_sha256"),
            metadata.get("preprocessing_profile"),
            tuple(data.channel_names),
            tuple(data.node_ids),
            tuple(data.x.shape),
        )
        if common_contract is None:
            common_contract = contract
        elif contract != common_contract:
            raise ValueError("fold artifacts do not share source/preprocessing/tensor contract")
        group_sets = metadata["split_groups"]
        train, val, test = (set(group_sets[name]) for name in ("train", "val", "test"))
        if train & val or train & test or val & test:
            raise ValueError(f"{path} has group leakage between splits")
        group_positive = metadata["group_positive"]
        group_scenarios = metadata["group_scenarios"]
        positive_scenarios = {
            group_scenarios[group]
            for group, positive in group_positive.items()
            if positive
        }
        for split_name in ("val", "test"):
            covered = {
                group_scenarios[group]
                for group in group_sets[split_name]
                if group_positive[group]
            }
            if covered != positive_scenarios:
                raise ValueError(f"{path} {split_name} lacks a positive scenario")
        for group in test:
            if group_positive[group]:
                test_counts[group] = test_counts.get(group, 0) + 1
        records.append(
            {
                "fold": int(metadata["split_fold"]),
                "path": str(path),
                "processed_fingerprint": processed_fingerprint(path),
                "split_label_counts": metadata["split_label_counts"],
                "split_scenarios": metadata["split_scenarios"],
            }
        )
    folds = sorted(record["fold"] for record in records)
    if folds != [0, 1, 2]:
        raise ValueError(f"expected folds [0, 1, 2], found {folds}")
    repeated = {group: count for group, count in test_counts.items() if count != 1}
    if repeated:
        raise ValueError(f"positive event groups are not test-once across folds: {repeated}")
    assert common_contract is not None
    return {
        "kind": "fire_cv_preprocessing_manifest",
        "paper_eligible_runs": False,
        "preprocessing_protocol_complete": True,
        "source_sha256": common_contract[0],
        "preprocessing_profile": common_contract[1],
        "channels": list(common_contract[2]),
        "node_ids": list(common_contract[3]),
        "shape": list(common_contract[4]),
        "positive_event_groups": len(test_counts),
        "folds": sorted(records, key=lambda record: record["fold"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify that three fire artifacts form a leak-free event-group CV."
    )
    parser.add_argument("paths", nargs=3, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--task-prefix", default="indoor_fire_cv_fold")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "paths": [str(path) for path in args.paths]}))
        return
    result = validate_folds(args.paths)
    if args.run_root is not None:
        result["exploratory_results"] = summarize_runs(
            args.run_root, result["folds"], args.seed, args.task_prefix
        )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
