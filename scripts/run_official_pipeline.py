#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.paths import resolve_data_root
from autorole.train.checkpoint_selection import CHECKPOINT_SELECTIONS


@dataclass
class Job:
    name: str
    cmd: list[str]
    out_dir: Path
    log_path: Path
    dependencies: tuple[str, ...] = ()
    gpu: int | None = None


STAGE_ORDER = ("teacher", "student", "autorole", "qat")
CHECKPOINT_NAMES = {
    "teacher": "teacher.pt",
    "student": "student.pt",
    "autorole": "autorole.pt",
    "qat": "qat.pt",
}
PARENT_STAGE = {"student": "teacher", "autorole": "student", "qat": "autorole"}


def _stage_epoch_budget(values: list[str] | None, default: int) -> dict[str, int]:
    if int(default) <= 0:
        raise ValueError("default epoch budget must be positive")
    budgets = {stage: int(default) for stage in STAGE_ORDER}
    seen: set[str] = set()
    for value in values or []:
        stage, separator, raw_epochs = value.partition("=")
        if not separator or stage not in STAGE_ORDER or stage in seen:
            raise ValueError(
                "stage epochs require unique teacher=N, student=N, autorole=N, or qat=N"
            )
        try:
            epochs = int(raw_epochs)
        except ValueError as error:
            raise ValueError(f"invalid epoch budget {value!r}") from error
        if epochs <= 0:
            raise ValueError("stage epoch budgets must be positive")
        budgets[stage] = epochs
        seen.add(stage)
    return budgets


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _available_gpus() -> list[int]:
    try:
        import torch

        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except Exception:
        pass
    return []


def _dataset_name(preprocess_config: str) -> str:
    cfg = _load_yaml(ROOT / preprocess_config)
    return str(cfg.get("data", {}).get("dataset"))


def preprocess_datasets(
    matrix: dict,
    data_root: str,
    force: bool,
    *,
    selected_tasks: list[str] | None = None,
    allow_optional_skip: bool = True,
) -> set[str]:
    task_names = set(selected_tasks or matrix["tasks"])
    unknown_tasks = task_names.difference(matrix["tasks"])
    if unknown_tasks:
        raise ValueError(f"unknown tasks: {sorted(unknown_tasks)}")
    required_datasets = {
        matrix["tasks"][task]["dataset"] for task in task_names
    }
    available: set[str] = set()
    for key, info in matrix["datasets"].items():
        if key not in required_datasets:
            continue
        processed = ROOT / info["processed"]
        if (processed / "data.npz").exists() and not force:
            print(f"[preprocess] skip existing {processed.relative_to(ROOT)}")
            available.add(key)
            continue
        if info.get("availability") == "manual_optional":
            manual_root = resolve_data_root(data_root) / info["raw_root"]
            required_glob = str(info.get("required_glob", "*"))
            source_present = manual_root.is_dir() and any(manual_root.rglob(required_glob))
            if not source_present:
                message = (
                    f"manual dataset {key} is absent at {manual_root}; "
                    "follow its Download All instruction"
                )
                if allow_optional_skip:
                    print(f"[preprocess] skip unavailable optional dataset: {message}")
                    continue
                raise FileNotFoundError(message)
        dataset = _dataset_name(info["preprocess_config"])
        cmd = [
            sys.executable,
            "scripts/preprocess_data.py",
            "--dataset",
            dataset,
            "--data-root",
            data_root,
            "--config",
            info["preprocess_config"],
            "--out",
            info["processed"],
        ]
        preprocess_args = info.get("preprocess_args", [])
        if not isinstance(preprocess_args, list):
            raise ValueError(f"dataset {key} preprocess_args must be a list")
        cmd.extend(str(value) for value in preprocess_args)
        print(f"[preprocess] {key}: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=ROOT, check=True)
        available.add(key)
    return available


def build_jobs(
    args,
    matrix: dict,
    log_dir: Path,
    available_datasets: set[str] | None = None,
) -> list[Job]:
    if args.paper_eligible:
        raise ValueError(
            "legacy official pipeline cannot self-declare paper eligibility; "
            "run as preliminary and validate evidence separately"
        )
    pretrain_checkpoint = getattr(args, "pretrain_checkpoint", None)
    pretrain_sha256 = getattr(args, "pretrain_checkpoint_sha256", None)
    if (pretrain_checkpoint is None) != (pretrain_sha256 is None):
        raise ValueError("pretraining initialization requires both checkpoint path and SHA-256")
    seeds = [int(s) for s in (args.seeds or matrix.get("seeds", [7]))]
    if args.profile == "preliminary" and args.seeds is None:
        seeds = seeds[:1]
    selected_tasks = set(args.tasks or matrix["tasks"].keys())
    unknown_tasks = selected_tasks.difference(matrix["tasks"])
    if unknown_tasks:
        raise ValueError(f"unknown tasks: {sorted(unknown_tasks)}")
    selected_methods = set(args.methods or STAGE_ORDER)
    unknown = selected_methods.difference(STAGE_ORDER)
    if unknown:
        raise ValueError(f"unknown staged methods: {sorted(unknown)}")
    if pretrain_checkpoint is not None and (
        len(selected_tasks) != 1 or len(seeds) != 1 or "student" not in selected_methods
    ):
        raise ValueError(
            "one pretraining parent may target exactly one task and one seed including student"
        )
    epoch_budgets = _stage_epoch_budget(
        getattr(args, "stage_epochs", None), args.epochs
    )
    run_root = ROOT / matrix["artifact_policy"]["official_run_root"]
    if args.profile == "preliminary":
        run_root = run_root / "_exploratory"
    jobs: list[Job] = []
    for task_name, task_info in matrix["tasks"].items():
        if task_name not in selected_tasks:
            continue
        if available_datasets is not None and task_info["dataset"] not in available_datasets:
            print(f"[plan] skip {task_name}: processed dataset is unavailable")
            continue
        processed = matrix["datasets"][task_info["dataset"]]["processed"]
        task_value = (
            str(task_info.get("config", task_name)).split("/")[-1].removesuffix(".yaml")
            if args.task_from_config_name
            else str(
                _load_yaml(ROOT / task_info["config"])
                .get("experiment", {})
                .get("task", task_name)
            )
        )
        for method in STAGE_ORDER:
            if method not in selected_methods:
                continue
            stage = method
            for seed in seeds:
                out_dir = run_root / task_name / method / f"seed_{seed}"
                job_name = f"{task_name}.{method}.seed_{seed}"
                cmd = [
                    sys.executable,
                    "scripts/train_official.py",
                    "--stage",
                    stage,
                    "--method",
                    method,
                    "--task",
                    task_value,
                    "--config",
                    task_info["config"],
                    "--processed",
                    processed,
                    "--out",
                    str(out_dir.relative_to(ROOT)),
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(epoch_budgets[stage]),
                    "--device",
                    args.device,
                    "--run-kind",
                    "official" if args.profile == "official" else "exploratory",
                ]
                if args.max_steps:
                    cmd.extend(["--max-steps", str(args.max_steps)])
                checkpoint_selection = (
                    getattr(args, "qat_checkpoint_selection", "best_val")
                    if method == "qat"
                    else getattr(args, "upstream_checkpoint_selection", "final")
                )
                cmd.extend(["--checkpoint-selection", checkpoint_selection])
                if method == "student" and pretrain_checkpoint is not None:
                    cmd.extend(
                        [
                            "--pretrain-checkpoint",
                            str(pretrain_checkpoint),
                            "--pretrain-checkpoint-sha256",
                            str(pretrain_sha256),
                        ]
                    )
                dependencies: tuple[str, ...] = ()
                if method in PARENT_STAGE:
                    parent_stage = PARENT_STAGE[method]
                    parent_dir = run_root / task_name / parent_stage / f"seed_{seed}"
                    parent_path = parent_dir / CHECKPOINT_NAMES[parent_stage]
                    parent_flag = (
                        "--teacher-checkpoint" if method == "student" else "--init-checkpoint"
                    )
                    cmd.extend([parent_flag, str(parent_path.relative_to(ROOT))])
                    if parent_stage in selected_methods:
                        dependencies = (f"{task_name}.{parent_stage}.seed_{seed}",)
                jobs.append(
                    Job(
                        job_name,
                        cmd,
                        out_dir,
                        log_dir / f"{job_name}.log",
                        dependencies,
                    )
                )
    return jobs


def run_jobs(jobs: list[Job], gpu_ids: list[int], parallel: int, continue_on_error: bool) -> None:
    pending = {job.name: job for job in jobs}
    if len(pending) != len(jobs):
        raise ValueError("job names must be unique")
    running: dict[str, tuple[Job, subprocess.Popen, TextIO]] = {}
    succeeded: set[str] = set()
    failed: set[str] = set()
    blocked: set[str] = set()
    launch_count = 0
    parallel = max(1, int(parallel))
    while pending or running:
        for name, job in list(pending.items()):
            if any(dependency in failed or dependency in blocked for dependency in job.dependencies):
                blocked.add(name)
                pending.pop(name)
                print(f"[blocked] {name} dependency failed")

        ready = [
            job
            for job in pending.values()
            if all(dependency in succeeded for dependency in job.dependencies)
        ]
        while ready and len(running) < parallel:
            job = ready.pop(0)
            pending.pop(job.name)
            gpu = gpu_ids[launch_count % len(gpu_ids)] if gpu_ids else None
            launch_count += 1
            job.gpu = gpu
            env = os.environ.copy()
            if gpu is not None and job.cmd[job.cmd.index("--device") + 1].startswith("cuda"):
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_stream = job.log_path.open("w", encoding="utf-8")
            print(
                f"[start] {job.name} gpu={gpu if gpu is not None else 'cpu'} "
                f"log={_display_path(job.log_path)}"
            )
            proc = subprocess.Popen(
                job.cmd,
                cwd=ROOT,
                env=env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
            running[job.name] = (job, proc, log_stream)
        if pending and not running and not ready:
            unresolved = {name: job.dependencies for name, job in pending.items()}
            raise RuntimeError(f"unresolvable job dependencies: {unresolved}")
        if running:
            time.sleep(0.25)
        for name, (job, proc, log_stream) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log_stream.close()
            running.pop(name)
            if rc == 0:
                succeeded.add(name)
                print(f"[done] {job.name} ({len(succeeded)}/{len(jobs)})")
            else:
                print(f"[fail] {job.name} rc={rc} log={job.log_path}")
                failed.add(name)
                if not continue_on_error:
                    for _, other, stream in running.values():
                        other.terminate()
                        stream.close()
                    raise SystemExit(rc)
        print(
            f"[progress] succeeded={len(succeeded)} running={len(running)} "
            f"pending={len(pending)} failed={len(failed)} blocked={len(blocked)}"
        )
    if failed or blocked:
        raise SystemExit(f"{len(failed)} failed and {len(blocked)} blocked job(s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the official/exploratory AutoRole experiment pipeline.")
    parser.add_argument("--matrix", default="configs/official_runs.yaml")
    parser.add_argument("--data-root", default="/data/shared/datasets")
    parser.add_argument("--profile", choices=["preliminary", "official"], default="preliminary")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--stage-epochs",
        action="append",
        default=[],
        metavar="STAGE=N",
        help="Override one stage budget, for example --stage-epochs qat=24.",
    )
    parser.add_argument("--max-steps", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--upstream-checkpoint-selection",
        choices=CHECKPOINT_SELECTIONS,
        default="final",
        help=(
            "Keep final teacher/student/AutoRole parents by default; best_val is an "
            "explicit architecture-dependent search choice."
        ),
    )
    parser.add_argument(
        "--qat-checkpoint-selection",
        choices=CHECKPOINT_SELECTIONS,
        default="best_val",
        help="Select the QAT checkpoint using validation only (recommended) or final epoch.",
    )
    parser.add_argument("--parallel-gpus", type=int, default=None)
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--paper-eligible", action="store_true")
    parser.add_argument("--pretrain-checkpoint")
    parser.add_argument("--pretrain-checkpoint-sha256")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--task-from-config-name", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.paper_eligible:
        parser.error(
            "legacy official pipeline cannot self-declare paper eligibility; "
            "run as preliminary and validate evidence separately"
        )

    matrix = _load_yaml(ROOT / args.matrix)
    available_datasets = None
    if not args.skip_preprocess and not args.dry_run:
        available_datasets = preprocess_datasets(
            matrix,
            args.data_root,
            args.force_preprocess,
            selected_tasks=args.tasks,
            allow_optional_skip=args.tasks is None,
        )
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / matrix["artifact_policy"]["official_run_root"] / "_logs" / stamp
    jobs = build_jobs(args, matrix, log_dir, available_datasets)
    if args.dry_run:
        for job in jobs:
            print(
                f"[dry-run] {job.name} dependencies={list(job.dependencies)} "
                f"cmd={' '.join(job.cmd)}"
            )
        return
    if not jobs:
        raise SystemExit("no runnable jobs; check task selection and processed datasets")
    gpus = _available_gpus() if args.device.startswith("cuda") else []
    if args.parallel_gpus is not None:
        gpus = gpus[: max(0, args.parallel_gpus)]
    parallel = len(gpus) if gpus else 1
    epoch_budgets = _stage_epoch_budget(args.stage_epochs, args.epochs)
    print(
        f"[plan] jobs={len(jobs)} profile={args.profile} "
        f"stage_epochs={epoch_budgets} "
        f"upstream_selection={args.upstream_checkpoint_selection} "
        f"qat_selection={args.qat_checkpoint_selection} "
        f"max_steps={args.max_steps} gpus={gpus}"
    )
    run_jobs(jobs, gpus, parallel, args.continue_on_error)
    print("[complete] pipeline finished")


if __name__ == "__main__":
    main()
