"""Cross-validation summaries bound to causal evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
from typing import Iterable

from autorole.train.checkpoint_evaluation import evaluation_protocol_current
from autorole.train.checkpoints import sha256_file
from autorole.train.evaluation import EVALUATION_PROTOCOL


SUMMARY_METRICS = ("auprc", "auroc", "calibrated_f1", "loss", "task_coverage")


def _aggregate(values: list[float]) -> dict[str, object]:
    return {
        "values": values,
        "mean": statistics.mean(values),
        "population_std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def summarize_cross_validation(
    root: str | Path,
    *,
    run_prefix: str,
    folds: Iterable[int],
    stages: Iterable[str],
    seed: int,
    split: str = "test",
) -> dict[str, object]:
    """Aggregate exact per-fold evaluations without selecting on test."""

    root = Path(root)
    folds = tuple(int(value) for value in folds)
    stages = tuple(str(value) for value in stages)
    if not run_prefix or not folds or not stages or split not in {"train", "val", "test"}:
        raise ValueError("summary needs a prefix, folds, stages, and a supported split")
    summaries: dict[str, object] = {}
    for stage in stages:
        records = []
        for fold in folds:
            stage_dir = root / f"{run_prefix}_fold_{fold}" / stage / f"seed_{seed}"
            evaluation_path = stage_dir / "evaluation.json"
            manifest_path = stage_dir / "run_manifest.json"
            if not evaluation_protocol_current(evaluation_path):
                raise ValueError(f"stale evaluation protocol: {evaluation_path}")
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            evaluation_sha256 = sha256_file(evaluation_path)
            if (
                manifest.get("evaluation_protocol") != EVALUATION_PROTOCOL
                or manifest.get("evaluation_sha256") != evaluation_sha256
            ):
                raise ValueError(f"evaluation manifest binding failed: {manifest_path}")
            metrics = evaluation[split]
            values = {}
            for name in SUMMARY_METRICS:
                value = metrics.get(name)
                if not isinstance(value, (int, float)):
                    raise ValueError(f"{evaluation_path} is missing numeric {name}")
                values[name] = float(value)
            records.append(
                {
                    "fold": fold,
                    **values,
                    "steps": int(metrics["steps"]),
                    "selection_policy": metrics["selection_policy"],
                    "evaluation_sha256": evaluation_sha256,
                    "checkpoint_sha256": manifest["checkpoint_sha256"],
                }
            )
        summaries[stage] = {
            "fold_records": records,
            "aggregate": {
                name: _aggregate([record[name] for record in records])
                for name in SUMMARY_METRICS
            },
        }
    return {
        "schema": "autorole.cv-evaluation-summary-v2",
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "claim_scope": "exploratory_checkpoint_reevaluation_not_final_model_selection",
        "selection_rule": "validation_only; test aggregated after checkpoints are fixed",
        "root": str(root),
        "run_prefix": run_prefix,
        "folds": list(folds),
        "stages": list(stages),
        "seed": int(seed),
        "split": split,
        "summaries": summaries,
    }


__all__ = ["summarize_cross_validation"]
