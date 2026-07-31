#!/usr/bin/env python3
"""Train matched export-compatible cells and summarize a validation Pareto set."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.deployable_profile import (
    DEFAULT_DEPLOYABLE_CANDIDATES,
    pareto_names,
    parse_candidate,
    resource_rows,
    summarize_candidate,
)
from autorole.train.official import train_official_stage
from autorole.utils.config import load_config


STAGES = ("teacher", "student", "autorole", "qat")
CHECKPOINT = {
    "teacher": "teacher.pt",
    "student": "student.pt",
    "autorole": "autorole.pt",
    "qat": "qat.pt",
}


def _evaluation(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint_matches(path: Path, stage: str, seed: int, shape: dict) -> bool:
    if not path.is_file() or not (path.parent / "evaluation.json").is_file():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = payload.get("cfg", {}).get("model", {})
    return (
        payload.get("stage") == stage
        and int(payload.get("seed", payload.get("cfg", {}).get("seed", -1))) == seed
        and all(int(model.get(key, -1)) == value for key, value in shape.items())
    )


def _run_chain(args, candidate, seed: int) -> dict[str, object]:
    cfg = candidate.apply(load_config(args.config))
    seed_root = args.out / candidate.name / f"seed_{seed}"
    parent: Path | None = None
    evaluations = {}
    for stage in STAGES:
        stage_dir = seed_root / stage
        checkpoint = stage_dir / CHECKPOINT[stage]
        if args.resume and _checkpoint_matches(checkpoint, stage, seed, candidate.shape):
            print(f"[resume] {candidate.name} seed={seed} stage={stage}")
        else:
            kwargs = {}
            if stage == "student":
                kwargs["teacher_checkpoint"] = str(parent)
            elif stage in {"autorole", "qat"}:
                kwargs["init_checkpoint"] = str(parent)
            print(f"[train] {candidate.name} seed={seed} stage={stage}")
            train_official_stage(
                stage,
                cfg,
                str(args.processed),
                str(stage_dir),
                task=args.task,
                method=stage,
                seed=seed,
                epochs=args.qat_epochs if stage == "qat" else args.epochs,
                max_steps=args.max_steps,
                device=args.device,
                run_kind="exploratory",
                **kwargs,
            )
        parent = checkpoint
        evaluations[stage] = _evaluation(stage_dir / "evaluation.json")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    autorole = evaluations["autorole"]
    qat = evaluations["qat"]
    return {
        "candidate": candidate.name,
        "seed": seed,
        "autorole_val_auprc": autorole["val"]["auprc"],
        "qat_val_auprc": qat["val"]["auprc"],
        "qat_val_calibrated_f1": qat["val"]["calibrated_f1"],
        "qat_test_auprc": qat["test"]["auprc"],
        "qat_test_calibrated_f1": qat["test"]["calibrated_f1"],
        "qat_checkpoint": str(parent),
    }


def _plan(args, candidates) -> dict[str, object]:
    return {
        "claim_scope": "matched_exploratory_training_not_global_architecture_optimum",
        "selection_metric": "mean QAT validation AUPRC only; test excluded from selection",
        "config": str(args.config),
        "processed": str(args.processed),
        "epochs": args.epochs,
        "qat_epochs": args.qat_epochs,
        "max_steps": args.max_steps,
        "device": args.device,
        "seeds": args.seeds,
        "candidates": [candidate.as_dict() for candidate in candidates],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/indoor_fire_pm_deploy_profile.yaml"),
    )
    parser.add_argument(
        "--processed",
        type=Path,
        default=Path("data/processed/official/indoor_fire_pm_fold_0"),
    )
    parser.add_argument("--task", default="external_event_validation")
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 23])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--qat-epochs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out", type=Path, default=Path("runs/architecture/_exploratory/pm_deployable")
    )
    parser.add_argument("--resource-report", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.qat_epochs, args.max_steps) <= 0 or not args.seeds:
        parser.error("epochs, qat-epochs, max-steps, and seeds must be positive")
    try:
        candidates = (
            tuple(parse_candidate(value) for value in args.candidate)
            if args.candidate
            else DEFAULT_DEPLOYABLE_CANDIDATES
        )
    except ValueError as error:
        parser.error(str(error))
    payload = _plan(args, candidates)
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    resources = {}
    if args.resource_report is not None:
        resources = resource_rows(
            json.loads(args.resource_report.read_text(encoding="utf-8"))
        )
    raw_runs = []
    summaries = []
    for candidate in candidates:
        candidate_runs = [_run_chain(args, candidate, seed) for seed in args.seeds]
        raw_runs.extend(candidate_runs)
        key = (
            candidate.hidden_dim,
            candidate.sensor_embed_dim,
            candidate.msg_embed_dim,
            candidate.message_dim,
            candidate.state_depth,
        )
        summaries.append(
            summarize_candidate(candidate, candidate_runs, resources.get(key))
        )
    payload.update(
        {
            "runs": raw_runs,
            "summaries": summaries,
            "pareto_candidates": pareto_names(summaries),
            "pareto_scope": (
                "validation AUPRC versus linked Flash, estimated MACs, and estimated "
                "scratch; board cycles and energy are not included"
            ),
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "report.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
