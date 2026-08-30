#!/usr/bin/env python3
"""Run the five-real-dataset matched-update shared-heavy smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.real_multidataset_fiveway import (
    EXPECTED_DATASETS,
    run_five_dataset_shared_heavy,
    summarize_five_dataset,
)
from autorole.train.real_multidataset_smoke import (
    materialize_real_batches,
    run_matched_update_analysis,
)


def _commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _reset_audit(batches) -> dict[str, object]:
    result = {}
    for dataset_id in batches.train:
        result[dataset_id] = {}
        for split, collection in (
            ("train", batches.train[dataset_id]),
            ("validation", batches.validation[dataset_id]),
        ):
            tasks = [batch.microbatches[0] for batch in collection]
            result[dataset_id][split] = {
                "batch_count": len(tasks),
                "all_first_steps_reset": all(bool(task.reset_mask[:, 0].all()) for task in tasks),
                "raw_starts": [
                    int(start) for task in tasks for start in task.metadata["raw_starts"]
                ],
            }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        sources = {name: Path(path) for name, path in config["sources"].items()}
        if set(sources) != EXPECTED_DATASETS:
            raise ValueError("sources must be exactly the declared five real datasets")
        seeds = tuple(int(value) for value in config["seeds"])
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("seeds must be non-empty and unique")
        if args.device != "cpu":
            raise ValueError("the bounded exploratory contract is CPU-only")
        if args.dry_run:
            seeds = seeds[:1]
        rows = []
        source_stats = None
        audits = {}
        for seed in seeds:
            batches = materialize_real_batches(
                sources,
                updates=1 if args.dry_run else int(config["updates"]),
                validation_batches=1 if args.dry_run else int(config["validation_batches"]),
                sequence_length=int(config["sequence_length"]),
                batch_size=int(config["batch_size"]),
                mask_ratio=float(config["mask_ratio"]),
                seed=seed,
                pamap2_max_rows_per_subject=int(config["pamap2_max_rows_per_subject"]),
            )
            source_stats = batches.source_stats
            audits[str(seed)] = _reset_audit(batches)
            if args.dry_run:
                continue
            common = {
                "hidden_dim": int(config["hidden_dim"]),
                "learning_rate": float(config["learning_rate"]),
                "seed": seed,
                "device": args.device,
            }
            baseline = run_matched_update_analysis(batches, **common)
            conditional = run_five_dataset_shared_heavy(batches, **common)
            rows.append(
                {
                    "seed": seed,
                    "single_validation": baseline["single_validation"],
                    "naive_validation": baseline["joint_validation"],
                    "conditional_validation": conditional["validation"],
                    "base_parameter_counts": baseline["parameter_counts"],
                    "conditional_shared_extra_parameters": conditional[
                        "shared_extra_parameters"
                    ],
                    "conditional_private_extra_parameters": conditional[
                        "private_extra_parameters"
                    ],
                    "conditional_private_parameters_per_dataset": conditional[
                        "private_parameters_per_dataset"
                    ],
                }
            )
        result: dict[str, object] = {
            "contract_id": config["contract_id"],
            "config": str(args.config),
            "commit": _commit(),
            "seeds": list(seeds),
            "device": args.device,
            "dry_run": args.dry_run,
            "sources": source_stats,
            "reset_audit": audits,
        }
        if not args.dry_run:
            counts = {
                (
                    row["conditional_shared_extra_parameters"],
                    row["conditional_private_extra_parameters"],
                    row["conditional_private_parameters_per_dataset"],
                )
                for row in rows
            }
            if counts != {(81, 15, 3)}:
                raise RuntimeError(f"conditional parameter split is not 81/15/3: {counts}")
            hydraulic_stats = source_stats["uci_hydraulic"]
            if (
                hydraulic_stats["physical_topology_provenance"] != "absent"
                or hydraulic_stats["topology_claim"]
                != "virtual_graphs_are_communication_stress_tests_not_physical_geometry"
            ):
                raise RuntimeError("UCI Hydraulic topology claim boundary is not preserved")
            result["comparison_contract"] = {
                "conditions": ["single", "naive_joint", "bounded_shared81_private15"],
                "optimizer_updates_per_model": int(config["updates"]),
                "per_dataset_microbatches": int(config["updates"]),
                "same_materialized_windows_across_conditions": True,
                "same_base_initialization": True,
                "joint_datasets_per_update": 5,
                "single_datasets_per_update": 1,
                "not_matched": ["total_examples_and_compute_per_optimizer_update"],
                "extra_parameters": 96,
                "shared_private_split": [81, 15],
                "private_parameters_per_dataset": 3,
                "residual_bound": "elementwise_tanh",
                "validation_tuning": False,
                "pamap2_row_limit_per_subject": int(config["pamap2_max_rows_per_subject"]),
                "pamap2_split_provenance": "repo_subject_disjoint_not_uci_official",
                "hydraulic_split": "complete_profile_run_groups",
                "hydraulic_topology": "absent_not_virtualized_for_this_smoke",
            }
            result["seed_results"] = rows
            result["summary"] = summarize_five_dataset(rows)
            output = args.out
            if output is None:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                output = ROOT / "runs" / "real_multidataset_fiveway" / stamp / "result.json"
            output.parent.mkdir(parents=True, exist_ok=False)
            result["raw_result"] = str(output)
            result["command"] = " ".join(sys.argv)
            output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))
    except (FileExistsError, FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
