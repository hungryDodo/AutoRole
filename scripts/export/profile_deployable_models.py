#!/usr/bin/env python3
"""Train matched export-compatible cells and summarize a validation Pareto set."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.deployable_profile import (
    DEFAULT_DEPLOYABLE_CANDIDATES,
    load_resource_report,
    pareto_names,
    parse_candidate,
    quality_deployment_contract,
    summarize_candidate,
)
from autorole.train.deployable_energy import load_deployable_energy_report
from autorole.train.deployable_runtime import load_deployable_runtime_report
from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import (
    chain_fingerprint,
    config_fingerprint,
    processed_fingerprint,
    sha256_file,
    split_fingerprint,
)
from autorole.train.checkpoint_evaluation import (
    evaluation_protocol_current,
    reevaluate_stage_checkpoint,
)
from autorole.train.checkpoint_selection import CHECKPOINT_SELECTIONS
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.train.staged_training import stage_config_for_data, train_official_stage
from autorole.utils.config import apply_overrides, load_config
from autorole.utils.provenance import file_evidence, generator_provenance


STAGES = ("teacher", "student", "autorole", "qat")
CHECKPOINT = {
    "teacher": "teacher.pt",
    "student": "student.pt",
    "autorole": "autorole.pt",
    "qat": "qat.pt",
}


def _evaluation(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _same_optional_path(actual: object, expected: Path | None) -> bool:
    if expected is None:
        return actual is None
    return isinstance(actual, str) and Path(actual).resolve() == expected.resolve()


def _checkpoint_matches(
    path: Path,
    *,
    stage: str,
    seed: int,
    shape: dict,
    expected_cfg: dict,
    data_fingerprint: str,
    split_id: str,
    chain_id: str,
    task: str,
    parent: Path | None,
    epochs: int,
    max_steps: int,
    device: str,
    checkpoint_selection: str,
) -> bool:
    manifest_path = path.parent / "run_manifest.json"
    if not all(
        candidate.is_file()
        for candidate in (path, path.parent / "evaluation.json", manifest_path)
    ):
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checkpoint_sha256 = sha256_file(path)
        parent_sha256 = None if parent is None else sha256_file(parent)
        expected_config_fingerprint = config_fingerprint(expected_cfg)
        model = payload.get("cfg", {}).get("model", {})
        payload_selection = payload.get("checkpoint_selection")
        manifest_selection = manifest.get("checkpoint_selection")
        if payload_selection is None and checkpoint_selection == "final":
            payload_selection = {"protocol": "final"}
        if manifest_selection is None and checkpoint_selection == "final":
            manifest_selection = {"protocol": "final"}
        return (
            payload.get("stage") == stage
            and int(payload.get("seed", payload.get("cfg", {}).get("seed", -1)))
            == seed
            and payload.get("task") == task
            and payload.get("data_fingerprint") == data_fingerprint
            and payload.get("split_id") == split_id
            and payload.get("chain_id") == chain_id
            and payload.get("config_fingerprint") == expected_config_fingerprint
            and config_fingerprint(payload.get("cfg", {}))
            == expected_config_fingerprint
            and _same_optional_path(payload.get("parent_checkpoint"), parent)
            and payload.get("parent_sha256") == parent_sha256
            and all(int(model.get(key, -1)) == value for key, value in shape.items())
            and manifest.get("checkpoint_sha256") == checkpoint_sha256
            and manifest.get("config_fingerprint") == expected_config_fingerprint
            and manifest.get("data_fingerprint") == data_fingerprint
            and manifest.get("split_id") == split_id
            and manifest.get("chain_id") == chain_id
            and manifest.get("task") == task
            and manifest.get("stage") == stage
            and manifest.get("seed") == seed
            and manifest.get("epochs") == epochs
            and manifest.get("max_steps_requested") == max_steps
            and manifest.get("device") == device
            and isinstance(payload_selection, dict)
            and isinstance(manifest_selection, dict)
            and payload_selection.get("protocol") == checkpoint_selection
            and manifest_selection.get("protocol") == checkpoint_selection
            and (
                checkpoint_selection == "final"
                or (
                    payload_selection == manifest_selection
                    and isinstance(payload_selection.get("selected_epoch"), int)
                    and 0 <= payload_selection["selected_epoch"] < epochs
                    and isinstance(payload_selection.get("selected_value"), (int, float))
                )
            )
            and _same_optional_path(manifest.get("parent_checkpoint"), parent)
            and manifest.get("parent_sha256") == parent_sha256
        )
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _quality_run_provenance(checkpoint: Path, payload: dict) -> dict[str, object]:
    manifest_path = checkpoint.parent / "run_manifest.json"
    evaluation_path = checkpoint.parent / "evaluation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint_evidence = file_evidence(
        checkpoint, purpose="qat_checkpoint", reproducible=False
    )
    direct_fields = (
        "stage",
        "task",
        "data_fingerprint",
        "split_id",
        "chain_id",
        "config_fingerprint",
    )
    if (
        checkpoint_evidence["sha256"] != manifest.get("checkpoint_sha256")
        or any(payload.get(name) != manifest.get(name) for name in direct_fields)
        or not evaluation_protocol_current(evaluation_path)
        or manifest.get("evaluation_protocol") != EVALUATION_PROTOCOL
        or manifest.get("evaluation_sha256") != sha256_file(evaluation_path)
        or manifest.get("evaluation_checkpoint_sha256")
        != checkpoint_evidence["sha256"]
    ):
        raise ValueError(f"QAT provenance disagrees with {manifest_path}")
    return {
        "schema": "autorole.quality-run-provenance-v1",
        "checkpoint": checkpoint_evidence,
        "evaluation": file_evidence(
            evaluation_path, purpose="quality_evaluation", reproducible=False
        ),
        "run_manifest": file_evidence(
            manifest_path, purpose="training_lineage_manifest", reproducible=False
        ),
        **{name: payload.get(name) for name in direct_fields},
        "training_git_commit": manifest.get("git_commit"),
    }


def _run_chain(args, candidate, seed: int) -> dict[str, object]:
    cfg = candidate.apply(apply_overrides(load_config(args.config), args.overrides))
    data = load_sensor_graph(args.processed)
    data_fingerprint = processed_fingerprint(args.processed)
    split_id = split_fingerprint(data.split.train)
    seed_root = args.out / candidate.name / f"seed_{seed}"
    parent: Path | None = None
    evaluations = {}
    for stage in STAGES:
        stage_dir = seed_root / stage
        checkpoint = stage_dir / CHECKPOINT[stage]
        expected_cfg = stage_config_for_data(cfg, data, args.task, stage)
        expected_cfg["seed"] = int(seed)
        chain_id = chain_fingerprint(expected_cfg, task=args.task, seed=seed)
        stage_epochs = args.qat_epochs if stage == "qat" else args.epochs
        stage_selection = (
            args.qat_checkpoint_selection
            if stage == "qat"
            else args.upstream_checkpoint_selection
        )
        if args.resume and _checkpoint_matches(
            checkpoint,
            stage=stage,
            seed=seed,
            shape=candidate.shape,
            expected_cfg=expected_cfg,
            data_fingerprint=data_fingerprint,
            split_id=split_id,
            chain_id=chain_id,
            task=args.task,
            parent=parent,
            epochs=stage_epochs,
            max_steps=args.max_steps,
            device=args.device,
            checkpoint_selection=stage_selection,
        ):
            print(f"[resume] {candidate.name} seed={seed} stage={stage}")
            evaluation_path = stage_dir / "evaluation.json"
            if getattr(args, "refresh_evaluation", False) or not evaluation_protocol_current(
                evaluation_path
            ):
                print(f"[reevaluate] {candidate.name} seed={seed} stage={stage}")
                reevaluate_stage_checkpoint(
                    checkpoint,
                    device=args.device,
                    max_steps_per_split=int(
                        expected_cfg.get("evaluation", {}).get(
                            "max_steps_per_split", 512
                        )
                    ),
                )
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
                epochs=stage_epochs,
                max_steps=args.max_steps,
                device=args.device,
                run_kind="exploratory",
                checkpoint_selection=stage_selection,
                **kwargs,
            )
        parent = checkpoint
        evaluations[stage] = _evaluation(stage_dir / "evaluation.json")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    autorole = evaluations["autorole"]
    qat = evaluations["qat"]
    qat_payload = torch.load(parent, map_location="cpu", weights_only=False)
    qat_cfg = qat_payload.get("cfg")
    if not isinstance(qat_cfg, dict):
        raise ValueError(f"QAT checkpoint {parent} is missing its resolved config")
    training_provenance = _quality_run_provenance(parent, qat_payload)
    return {
        "candidate": candidate.name,
        "seed": seed,
        "autorole_val_auprc": autorole["val"]["auprc"],
        "qat_val_auprc": qat["val"]["auprc"],
        "qat_val_calibrated_f1": qat["val"]["calibrated_f1"],
        "qat_test_auprc": qat["test"]["auprc"],
        "qat_test_calibrated_f1": qat["test"]["calibrated_f1"],
        "qat_checkpoint": str(parent),
        "training_provenance": training_provenance,
        "deployment_contract": quality_deployment_contract(qat_cfg),
    }


def _plan(args, candidates) -> dict[str, object]:
    return {
        "schema": "autorole.deployable-profile-report",
        "schema_version": 1,
        "generator": generator_provenance(ROOT, Path(__file__).resolve()),
        "claim_scope": "matched_exploratory_training_not_global_architecture_optimum",
        "selection_metric": "mean QAT validation AUPRC only; test excluded from selection",
        "config": str(args.config),
        "processed": str(args.processed),
        "epochs": args.epochs,
        "qat_epochs": args.qat_epochs,
        "qat_checkpoint_selection": args.qat_checkpoint_selection,
        "max_steps": args.max_steps,
        "device": args.device,
        "config_overrides": list(args.overrides),
        "upstream_checkpoint_selection": args.upstream_checkpoint_selection,
        "refresh_evaluation": bool(getattr(args, "refresh_evaluation", False)),
        "resource_reports": [str(path.resolve()) for path in args.resource_report],
        "energy_reports": [str(path.resolve()) for path in args.energy_report],
        "runtime_reports": [str(path.resolve()) for path in args.runtime_report],
        "allow_provisional_energy": bool(args.allow_provisional_energy),
        "allow_provisional_runtime": bool(args.allow_provisional_runtime),
        "include_measured_energy": bool(args.include_measured_energy),
        "include_measured_latency": bool(args.include_measured_latency),
        "seeds": args.seeds,
        "candidates": [candidate.as_dict() for candidate in candidates],
    }


def _console_result(report: Path, payload: dict) -> dict[str, object]:
    keep = (
        "candidate",
        "shape",
        "run_count",
        "mean_autorole_val_auprc",
        "mean_qat_val_auprc",
        "std_qat_val_auprc",
        "mean_qat_test_auprc",
        "mean_measured_decision_energy_uj",
        "measured_latency_us_p95",
    )
    return {
        "schema": payload["schema"],
        "report": str(report),
        "qat_checkpoint_selection": payload["qat_checkpoint_selection"],
        "upstream_checkpoint_selection": payload.get(
            "upstream_checkpoint_selection", "final"
        ),
        "summaries": [
            {key: summary[key] for key in keep if key in summary}
            for summary in payload["summaries"]
        ],
        "pareto_candidates": payload["pareto_candidates"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Explicit reusable model/data config; historical experiment configs are retired.",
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
    parser.add_argument(
        "--upstream-checkpoint-selection",
        choices=CHECKPOINT_SELECTIONS,
        default="final",
        help="Select teacher/student/AutoRole parents on validation or keep final epochs.",
    )
    parser.add_argument(
        "--qat-checkpoint-selection",
        choices=CHECKPOINT_SELECTIONS,
        default="final",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable dotted config override recorded in the profile report.",
    )
    parser.add_argument("--max-steps", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out", type=Path, default=Path("runs/architecture/_exploratory/pm_deployable")
    )
    parser.add_argument("--resource-report", type=Path, action="append", default=[])
    parser.add_argument("--energy-report", type=Path, action="append", default=[])
    parser.add_argument("--runtime-report", type=Path, action="append", default=[])
    parser.add_argument("--allow-provisional-energy", action="store_true")
    parser.add_argument("--allow-provisional-runtime", action="store_true")
    parser.add_argument("--include-measured-energy", action="store_true")
    parser.add_argument("--include-measured-latency", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.qat_epochs, args.max_steps) <= 0 or not args.seeds:
        parser.error("epochs, qat-epochs, max-steps, and seeds must be positive")
    try:
        apply_overrides(load_config(args.config), args.overrides)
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
    resource_provenance = {}
    resource_reports = []
    for path in args.resource_report:
        report_rows, provenance = load_resource_report(path)
        overlap = set(resources) & set(report_rows)
        if overlap:
            raise ValueError(f"duplicate resource shape across reports: {sorted(overlap)}")
        resources.update(report_rows)
        resource_provenance.update({key: provenance for key in report_rows})
        resource_reports.append(provenance)
    energies = {}
    energy_provenance = {}
    energy_reports = []
    for path in args.energy_report:
        report_rows, provenance = load_deployable_energy_report(
            path, allow_provisional=args.allow_provisional_energy
        )
        if args.include_measured_energy and provenance["paper_eligible"] is not True:
            raise ValueError(
                "provisional energy can be displayed as a diagnostic but cannot enter "
                "the measured-energy Pareto"
            )
        overlap = set(energies) & set(report_rows)
        if overlap:
            raise ValueError(
                f"duplicate measured energy for resource artifacts: {sorted(overlap)}"
            )
        energies.update(report_rows)
        energy_provenance.update({key: provenance for key in report_rows})
        energy_reports.append(provenance)
    runtimes = {}
    runtime_provenance = {}
    runtime_reports = []
    for path in args.runtime_report:
        report_rows, provenance = load_deployable_runtime_report(
            path, allow_provisional=args.allow_provisional_runtime
        )
        if args.include_measured_latency and provenance["paper_eligible"] is not True:
            raise ValueError(
                "provisional runtime can be displayed as a diagnostic but cannot enter "
                "the measured-latency Pareto"
            )
        overlap = set(runtimes) & set(report_rows)
        if overlap:
            raise ValueError(
                f"duplicate board runtime for resource artifacts: {sorted(overlap)}"
            )
        runtimes.update(report_rows)
        runtime_provenance.update({key: provenance for key in report_rows})
        runtime_reports.append(provenance)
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
        resource = resources.get(key)
        artifact_id = (
            None if resource is None else resource["artifact_identity_sha256"]
        )
        summaries.append(
            summarize_candidate(
                candidate,
                candidate_runs,
                resource,
                resource_provenance.get(key),
                energies.get(artifact_id),
                energy_provenance.get(artifact_id),
                runtimes.get(artifact_id),
                runtime_provenance.get(artifact_id),
            )
        )
    payload.update(
        {
            "runs": raw_runs,
            "summaries": summaries,
            "resource_reports": resource_reports,
            "energy_reports": energy_reports,
            "runtime_reports": runtime_reports,
            "pareto_candidates": pareto_names(
                summaries,
                include_measured_energy=args.include_measured_energy,
                include_measured_latency=args.include_measured_latency,
            ),
            "pareto_scope": (
                "validation AUPRC versus linked Flash, linked static SRAM, estimated "
                "MACs, estimated scratch"
                + (
                    ", and calibrated artifact-bound measured decision energy"
                    if args.include_measured_energy
                    else "; board energy is not included"
                )
                + (
                    ", and artifact-bound board p95 latency"
                    if args.include_measured_latency
                    else "; board latency is not included"
                )
            ),
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "report.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(_console_result(report, payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
