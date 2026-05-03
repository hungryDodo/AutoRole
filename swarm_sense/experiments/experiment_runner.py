"""Experiment runner for Phase 4.14 large-scale experiment execution.

CLI interface for running candidate experiments with:
- Parallel execution support
- Incremental CSV result writing
- Error capture and graceful handling
- Dry-run mode

Usage:
    python -m swarm_sense.experiments.experiment_runner \\
        --candidate-list docs/planning/phase4_14_workstreams/design_space/phase4_14_proxy_train_candidates.csv \\
        --dataset-config swarm_sense/experiments/configs/phase4_12_pamap2_subject_disjoint.yaml \\
        --split-protocol subject_disjoint \\
        --epochs 5 \\
        --seeds 1 \\
        --max-jobs 40 \\
        --parallel 2 \\
        --out docs/planning/phase4_14_workstreams/orchestrator/phase4_14_proxy_results.csv \\
        --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import torch

from swarm_sense.experiments.job_matrix import (
    filter_completed_jobs,
    generate_experiment_jobs,
    load_candidates,
    load_completed_experiments,
)
from swarm_sense.experiments.result_schema import ExperimentResult
from swarm_sense.training import train_pamap2


def run_experiment(
    candidate_id: str,
    family: str,
    model_config: Dict,
    epochs: int,
    seed: int,
    dataset_config_path: Optional[str] = None,
    split_protocol: str = "subject_disjoint",
    input_timesteps: int = 100,
    input_channels: int = 27,
) -> ExperimentResult:
    """Run a single experiment for a candidate model.

    Args:
        candidate_id: Unique identifier for the candidate
        family: Model family (e.g., cnn1d, dscnn, nas)
        model_config: Dict with model configuration (may include model_name)
        epochs: Number of training epochs
        seed: Random seed
        dataset_config_path: Path to YAML dataset config
        split_protocol: Data split protocol name
        input_timesteps: Input sequence length
        input_channels: Number of input channels

    Returns:
        ExperimentResult with all metrics and status
    """
    experiment_id = f"exp_{candidate_id}_s{seed}"
    result = ExperimentResult(
        experiment_id=experiment_id,
        candidate_id=candidate_id,
        family=family,
        dataset="pamap2",
        split_protocol=split_protocol,
        fold=0,
        seed=seed,
        epochs=epochs,
        input_timesteps=input_timesteps,
        input_channels=input_channels,
        status="running",
    )

    t0 = time.time()

    try:
        # Determine model name from config
        model_name = model_config.get("model_name", candidate_id)

        # Load dataset config
        if dataset_config_path:
            import yaml
            with open(dataset_config_path) as f:
                config = yaml.safe_load(f)
            data_root = Path(config.get("data_dir", "/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset"))
            window_size = config.get("window_size", input_timesteps)
            stride = config.get("stride", 50)
            train_subjects = config.get("train_subjects", [101, 102, 103, 104, 105, 106])
            val_subjects = config.get("val_subjects", [107])
            test_subjects = config.get("test_subjects", [108])
            use_optional = True
        else:
            data_root = Path("/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset")
            window_size = input_timesteps
            stride = 50
            train_subjects = [101, 102, 103, 104, 105, 106]
            val_subjects = [107]
            test_subjects = [108]
            use_optional = True

        # Load data
        X_train, y_train, X_val, y_val, X_test, y_test = train_pamap2.load_pamap2_real(
            data_root=data_root,
            window_size=window_size,
            stride=stride,
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            test_subjects=test_subjects,
            use_optional=use_optional,
        )

        # Run training
        train_result = train_pamap2.train_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            epochs=epochs,
            device="cpu",
            seed=seed,
        )

        # Populate result
        result.params = train_result.get("num_params", 0)
        result.val_f1 = train_result.get("best_val_macro_f1")
        result.test_f1 = train_result.get("best_test_macro_f1")
        result.macro_f1 = train_result.get("best_test_macro_f1")
        result.accuracy = train_result.get("best_test_accuracy")
        result.status = "completed"
        result.runtime_sec = round(time.time() - t0, 2)

    except Exception as e:
        result.status = "error"
        result.error = f"{type(e).__name__}: {str(e)}"
        result.runtime_sec = round(time.time() - t0, 2)

    return result


def write_results_incremental(results: List[ExperimentResult], csv_path: str) -> None:
    """Append results to CSV file, creating it if needed.

    Args:
        results: List of ExperimentResult objects
        csv_path: Path to output CSV
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ExperimentResult.csv_fieldnames()
    file_exists = csv_path.exists()

    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for result in results:
            writer.writerow(result.to_csv_row())


def run_batch(
    candidates: List[Dict],
    max_jobs: Optional[int] = None,
    parallel: int = 1,
    epochs: int = 5,
    seeds: Optional[List[int]] = None,
    dataset_config_path: Optional[str] = None,
    split_protocol: str = "subject_disjoint",
    out_path: Optional[str] = None,
    resume_from: Optional[str] = None,
    dry_run: bool = False,
) -> List[ExperimentResult]:
    """Run a batch of experiments.

    Args:
        candidates: List of candidate dicts
        max_jobs: Maximum number of jobs to run
        parallel: Number of parallel workers
        epochs: Training epochs per job
        seeds: List of seeds (default [1])
        dataset_config_path: Path to dataset YAML config
        split_protocol: Split protocol name
        out_path: Output CSV path
        resume_from: Existing results CSV to resume from
        dry_run: If True, only print jobs without running

    Returns:
        List of ExperimentResult objects
    """
    if seeds is None:
        seeds = [1]

    # Generate jobs
    jobs = generate_experiment_jobs(
        candidates=candidates,
        seeds=seeds,
        epochs=epochs,
        max_jobs=max_jobs,
    )

    # Resume: filter completed
    if resume_from:
        completed_set = load_completed_experiments(resume_from)
        if completed_set:
            original = len(jobs)
            jobs = filter_completed_jobs(jobs, completed_set)
            print(f"[INFO] Resumed: skipped {original - len(jobs)} completed jobs ({len(jobs)} remaining)")
        else:
            print(f"[INFO] Resume: no completed jobs in {resume_from}")

    if not jobs:
        print("[INFO] No jobs to run")
        return []

    if dry_run:
        print(f"\n[DRY RUN] Would run {len(jobs)} jobs:")
        for job in jobs[:10]:
            print(f"  {job['experiment_id']}: {job['candidate_id']} (family={job['family']}, seed={job['seed']})")
        if len(jobs) > 10:
            print(f"  ... and {len(jobs) - 10} more")
        return []

    print(f"[INFO] Running {len(jobs)} jobs (parallel={parallel})")

    results: List[ExperimentResult] = []

    if parallel <= 1:
        # Sequential execution
        for i, job in enumerate(jobs):
            print(f"[{i+1}/{len(jobs)}] Running {job['experiment_id']}...", file=sys.stderr)
            result = run_experiment(
                candidate_id=job["candidate_id"],
                family=job["family"],
                model_config=job["model_config"],
                epochs=job["epochs"],
                seed=job["seed"],
                dataset_config_path=dataset_config_path,
                split_protocol=split_protocol,
                input_timesteps=job["input_timesteps"],
                input_channels=job["input_channels"],
            )
            results.append(result)

            # Incremental write
            if out_path:
                write_results_incremental([result], out_path)

            # Progress indicator
            status = result.status
            if result.status == "completed":
                print(f"  -> completed: macro_f1={result.macro_f1}, runtime={result.runtime_sec}s",
                      file=sys.stderr)
            else:
                print(f"  -> {status}: {result.error}", file=sys.stderr)
    else:
        # Parallel execution
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            future_to_job = {}
            for job in jobs:
                future = executor.submit(
                    run_experiment,
                    candidate_id=job["candidate_id"],
                    family=job["family"],
                    model_config=job["model_config"],
                    epochs=job["epochs"],
                    seed=job["seed"],
                    dataset_config_path=dataset_config_path,
                    split_protocol=split_protocol,
                    input_timesteps=job["input_timesteps"],
                    input_channels=job["input_channels"],
                )
                future_to_job[future] = job

            for i, future in enumerate(as_completed(future_to_job)):
                job = future_to_job[future]
                print(f"[{i+1}/{len(jobs)}] Completed {job['experiment_id']}", file=sys.stderr)
                try:
                    result = future.result()
                except Exception as e:
                    result = ExperimentResult(
                        experiment_id=job["experiment_id"],
                        candidate_id=job["candidate_id"],
                        family=job["family"],
                        status="error",
                        error=f"Executor error: {type(e).__name__}: {str(e)}",
                    )
                results.append(result)

                # Incremental write
                if out_path:
                    write_results_incremental([result], out_path)

                if result.status == "completed":
                    print(f"  -> macro_f1={result.macro_f1}, runtime={result.runtime_sec}s",
                          file=sys.stderr)
                else:
                    print(f"  -> {result.status}: {result.error}", file=sys.stderr)

    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Phase 4.14 candidate experiments at scale."
    )
    p.add_argument(
        "--candidate-list",
        type=str,
        required=True,
        help="Path to candidate list CSV",
    )
    p.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="Path to YAML dataset config",
    )
    p.add_argument(
        "--split-protocol",
        type=str,
        default="subject_disjoint",
        help="Data split protocol (default: subject_disjoint)",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Training epochs per job (default: 5)",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default="1",
        help="Comma-separated seeds (default: 1)",
    )
    p.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Maximum number of jobs to run (default: unlimited)",
    )
    p.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1, sequential)",
    )
    p.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output CSV path for results",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print jobs without running",
    )
    p.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to existing results CSV to resume from",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    # Parse seeds
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Load candidates
    try:
        candidates = load_candidates(args.candidate_list)
    except FileNotFoundError:
        print(f"[ERROR] Candidate list not found: {args.candidate_list}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to load candidates: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Loaded {len(candidates)} candidates", file=sys.stderr)

    # Run batch
    results = run_batch(
        candidates=candidates,
        max_jobs=args.max_jobs,
        parallel=args.parallel,
        epochs=args.epochs,
        seeds=seeds,
        dataset_config_path=args.dataset_config,
        split_protocol=args.split_protocol,
        out_path=args.out,
        resume_from=args.resume_from,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        completed = [r for r in results if r.status == "completed"]
        errors = [r for r in results if r.status == "error"]
        print(f"\n[INFO] Batch complete: {len(completed)} completed, {len(errors)} errors, "
              f"{len(results)} total", file=sys.stderr)
        if args.out:
            print(f"[INFO] Results written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()