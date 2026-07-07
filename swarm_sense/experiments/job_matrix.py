"""Job matrix for Phase 4.14 experiment execution.

Generates experiment jobs from candidate list CSV and supports:
- Dry-run mode (print jobs without running)
- Max-jobs limit
- Resume (skip completed jobs if CSV exists)
- Fail-soft (continue on error, don't crash entire batch)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_candidates(path: str) -> List[Dict]:
    """Load candidates from CSV file.

    Args:
        path: Path to candidate list CSV with columns: candidate_id, family, model_config_json, ...

    Returns:
        List of candidate dicts.
    """
    candidates = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            candidate = dict(row)
            # Parse model_config_json if present
            if "model_config_json" in candidate and candidate["model_config_json"]:
                try:
                    candidate["model_config"] = json.loads(candidate["model_config_json"])
                except json.JSONDecodeError:
                    candidate["model_config"] = {}
            else:
                candidate["model_config"] = {}
            candidates.append(candidate)
    return candidates


def generate_experiment_jobs(
    candidates: List[Dict],
    seeds: List[int] = None,
    epochs: int = 5,
    max_jobs: Optional[int] = None,
    input_timesteps: int = 100,
    input_channels: int = 27,
) -> List[Dict]:
    """Generate experiment jobs from candidate list.

    Each job is a dict with all fields needed to run an experiment.

    Args:
        candidates: List of candidate dicts from load_candidates()
        seeds: List of seeds to run (default [1])
        epochs: Number of training epochs
        max_jobs: Maximum number of jobs to generate (None = unlimited)
        input_timesteps: Input sequence length
        input_channels: Number of input channels

    Returns:
        List of job dicts.
    """
    if seeds is None:
        seeds = [1]

    jobs = []
    job_id = 0
    for candidate in candidates:
        candidate_id = candidate.get("candidate_id", f"candidate_{job_id}")
        family = candidate.get("family", "unknown")
        model_name = candidate.get("model_name", candidate.get("model_config", {}).get("model_name", ""))

        for seed in seeds:
            job = {
                "experiment_id": f"exp_{job_id:04d}_{candidate_id}_s{seed}",
                "candidate_id": candidate_id,
                "family": family,
                "model_name": model_name,
                "model_config": candidate.get("model_config", {}),
                "raw_config": candidate.get("model_config_json", "{}"),
                "seed": seed,
                "epochs": epochs,
                "input_timesteps": input_timesteps,
                "input_channels": input_channels,
            }
            jobs.append(job)
            job_id += 1
            if max_jobs is not None and len(jobs) >= max_jobs:
                return jobs
    return jobs


def load_completed_experiments(csv_path: str) -> set:
    """Load set of completed experiment IDs from result CSV.

    Args:
        csv_path: Path to results CSV.

    Returns:
        Set of experiment_id strings that have status='completed' or 'error'.
    """
    completed = set()
    if not Path(csv_path).exists():
        return completed
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("status") in ("completed", "error"):
                    completed.add(row.get("experiment_id", ""))
    except Exception:
        pass
    return completed


def filter_completed_jobs(jobs: List[Dict], completed_set: set) -> List[Dict]:
    """Filter out jobs that are already completed.

    Args:
        jobs: List of job dicts.
        completed_set: Set of completed experiment IDs.

    Returns:
        List of jobs still needing to run.
    """
    return [j for j in jobs if j["experiment_id"] not in completed_set]


def print_job_summary(jobs: List[Dict], title: str = "Job Summary") -> None:
    """Print summary of jobs to be run (dry-run mode).

    Args:
        jobs: List of job dicts.
        title: Title for the summary output.
    """
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")
    print(f" Total jobs: {len(jobs)}")
    if jobs:
        families = set(j.get("family", "unknown") for j in jobs)
        candidates = set(j.get("candidate_id", "unknown") for j in jobs)
        seeds = set(j.get("seed", 1) for j in jobs)
        print(f" Unique families: {sorted(families)}")
        print(f" Unique candidates: {len(candidates)}")
        print(f" Seeds: {sorted(seeds)}")
        print(f"\n First 5 jobs:")
        for job in jobs[:5]:
            print(f"  {job['experiment_id']}: {job['candidate_id']} (family={job['family']}, seed={job['seed']})")
        if len(jobs) > 5:
            print(f"  ... and {len(jobs) - 5} more")
    print(f"{'='*60}\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Job matrix generator for Phase 4.14 experiments.")
    p.add_argument("--candidate-list", type=str, required=True,
                   help="Path to candidate list CSV")
    p.add_argument("--seeds", type=str, default="1",
                   help="Comma-separated list of seeds (default: 1)")
    p.add_argument("--epochs", type=int, default=5,
                   help="Number of training epochs (default: 5)")
    p.add_argument("--max-jobs", type=int, default=None,
                   help="Maximum number of jobs to generate (default: unlimited)")
    p.add_argument("--input-timesteps", type=int, default=100,
                   help="Input sequence length (default: 100)")
    p.add_argument("--input-channels", type=int, default=27,
                   help="Number of input channels (default: 27)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print jobs without running")
    p.add_argument("--resume-from", type=str, default=None,
                   help="Path to existing results CSV to resume from (skip completed jobs)")
    p.add_argument("--out", type=str, default=None,
                   help="Output path for job list CSV (optional)")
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

    print(f"[INFO] Loaded {len(candidates)} candidates from {args.candidate_list}")

    # Generate jobs
    jobs = generate_experiment_jobs(
        candidates=candidates,
        seeds=seeds,
        epochs=args.epochs,
        max_jobs=args.max_jobs,
        input_timesteps=args.input_timesteps,
        input_channels=args.input_channels,
    )

    # Resume: filter completed jobs
    if args.resume_from:
        completed = load_completed_experiments(args.resume_from)
        if completed:
            original_count = len(jobs)
            jobs = filter_completed_jobs(jobs, completed)
            print(f"[INFO] Resuming: skipped {original_count - len(jobs)} completed jobs ({len(jobs)} remaining)")
        else:
            print(f"[INFO] Resume: no completed jobs found in {args.resume_from}")

    print(f"[INFO] Generated {len(jobs)} experiment jobs")

    if args.dry_run:
        print_job_summary(jobs, f"Dry Run - {len(jobs)} Jobs to Execute")
        return

    if args.out:
        args.out = Path(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            if jobs:
                writer = csv.DictWriter(f, fieldnames=jobs[0].keys())
                writer.writeheader()
                writer.writerows(jobs)
        print(f"[INFO] Job matrix written to {args.out}")

    print_job_summary(jobs, "Job Matrix")


if __name__ == "__main__":
    main()