#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Job:
    name: str
    cmd: list[str]
    out_dir: Path
    log_path: Path
    gpu: int | None = None


def _load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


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


def preprocess_datasets(matrix: dict, data_root: str, force: bool) -> None:
    for key, info in matrix["datasets"].items():
        processed = ROOT / info["processed"]
        if (processed / "data.npz").exists() and not force:
            print(f"[preprocess] skip existing {processed.relative_to(ROOT)}")
            continue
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
        print(f"[preprocess] {key}: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=ROOT, check=True)


def build_jobs(args, matrix: dict, log_dir: Path) -> list[Job]:
    seeds = [int(s) for s in (args.seeds or matrix.get("seeds", [7]))]
    if args.profile == "preliminary" and args.seeds is None:
        seeds = seeds[:1]
    selected_tasks = set(args.tasks or matrix["tasks"].keys())
    selected_methods = set(args.methods or ["teacher", "student", "autorole"])
    run_root = ROOT / matrix["artifact_policy"]["official_run_root"]
    if args.profile == "preliminary":
        run_root = run_root / "_exploratory"
    jobs: list[Job] = []
    for task_name, task_info in matrix["tasks"].items():
        if task_name not in selected_tasks:
            continue
        processed = matrix["datasets"][task_info["dataset"]]["processed"]
        for method in ["teacher", "student", "autorole"]:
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
                    str(task_info.get("config", task_name)).split("/")[-1].removesuffix(".yaml")
                    if args.task_from_config_name
                    else str(_load_yaml(ROOT / task_info["config"]).get("experiment", {}).get("task", task_name)),
                    "--config",
                    task_info["config"],
                    "--processed",
                    processed,
                    "--out",
                    str(out_dir.relative_to(ROOT)),
                    "--seed",
                    str(seed),
                    "--epochs",
                    str(args.epochs),
                    "--device",
                    args.device,
                    "--run-kind",
                    "official" if args.profile == "official" else "exploratory",
                ]
                if args.max_steps:
                    cmd.extend(["--max-steps", str(args.max_steps)])
                if args.paper_eligible and args.profile == "official":
                    cmd.append("--paper-eligible")
                jobs.append(Job(job_name, cmd, out_dir, log_dir / f"{job_name}.log"))
    return jobs


def run_jobs(jobs: list[Job], gpu_ids: list[int], parallel: int, continue_on_error: bool) -> None:
    pending = list(jobs)
    running: list[tuple[Job, subprocess.Popen]] = []
    completed = 0
    failed: list[Job] = []
    parallel = max(1, int(parallel))
    while pending or running:
        while pending and len(running) < parallel:
            job = pending.pop(0)
            gpu = gpu_ids[(completed + len(running)) % len(gpu_ids)] if gpu_ids else None
            job.gpu = gpu
            env = os.environ.copy()
            if gpu is not None and job.cmd[job.cmd.index("--device") + 1].startswith("cuda"):
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_f = job.log_path.open("w", encoding="utf-8")
            print(f"[start] {job.name} gpu={gpu if gpu is not None else 'cpu'} log={job.log_path.relative_to(ROOT)}")
            proc = subprocess.Popen(job.cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
            running.append((job, proc))
        time.sleep(5)
        still: list[tuple[Job, subprocess.Popen]] = []
        for job, proc in running:
            rc = proc.poll()
            if rc is None:
                still.append((job, proc))
                continue
            completed += 1
            if rc == 0:
                print(f"[done] {job.name} ({completed}/{len(jobs)})")
            else:
                print(f"[fail] {job.name} rc={rc} log={job.log_path}")
                failed.append(job)
                if not continue_on_error:
                    for _, other in still:
                        other.terminate()
                    raise SystemExit(rc)
        running = still
        print(f"[progress] completed={completed} running={len(running)} pending={len(pending)} failed={len(failed)}")
    if failed:
        raise SystemExit(f"{len(failed)} job(s) failed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the official/exploratory AutoRole experiment pipeline.")
    parser.add_argument("--matrix", default="configs/official_runs.yaml")
    parser.add_argument("--data-root", default="/data/shared/datasets")
    parser.add_argument("--profile", choices=["preliminary", "official"], default="preliminary")
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parallel-gpus", type=int, default=None)
    parser.add_argument("--force-preprocess", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--paper-eligible", action="store_true")
    parser.add_argument("--task-from-config-name", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    matrix = _load_yaml(ROOT / args.matrix)
    if not args.skip_preprocess:
        preprocess_datasets(matrix, args.data_root, args.force_preprocess)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / matrix["artifact_policy"]["official_run_root"] / "_logs" / stamp
    jobs = build_jobs(args, matrix, log_dir)
    gpus = _available_gpus() if args.device.startswith("cuda") else []
    if args.parallel_gpus is not None:
        gpus = gpus[: max(0, args.parallel_gpus)]
    parallel = len(gpus) if gpus else 1
    if args.parallel_gpus is not None:
        parallel = max(1, args.parallel_gpus if gpus else 1)
    print(f"[plan] jobs={len(jobs)} profile={args.profile} epochs={args.epochs} max_steps={args.max_steps} gpus={gpus}")
    run_jobs(jobs, gpus, parallel, args.continue_on_error)
    print("[complete] pipeline finished")


if __name__ == "__main__":
    main()
