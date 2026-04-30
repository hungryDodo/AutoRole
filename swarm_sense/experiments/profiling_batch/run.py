"""Batch profiling runner for Phase 2.1.

Orchestrates sweep runs across (model, representation, bit_budget) combinations.
Supports dry-run and execute modes.

Usage:
    # Dry run — print what would be run
    python -m swarm_sense.experiments.profiling_batch.run \
        --config swarm_sense/experiments/configs/phase2_1_tiny.yaml \
        --out /tmp/phase2_1_out --dry-run

    # Execute runs
    python -m swarm_sense.experiments.profiling_batch.run \
        --config swarm_sense/experiments/configs/phase2_1_tiny.yaml \
        --out /tmp/phase2_1_out --execute

Env var resolution:
    If config has npz_path: null, runner checks SWARM_SENSE_UCI_HAR_PATH
    or SWARM_SENSE_WISDM_PATH env vars. If none are set, dry-run prints
    a helpful message instead of crashing.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml


PROFILING_BATCH_ROOT = Path(__file__).resolve().parents[3]  # swarm_research/
SWARM_SENSE_ROOT = PROFILING_BATCH_ROOT / "swarm_sense"
if str(PROFILING_BATCH_ROOT) not in sys.path:
    sys.path.insert(0, str(PROFILING_BATCH_ROOT))
if str(SWARM_SENSE_ROOT) not in sys.path:
    sys.path.insert(0, str(SWARM_SENSE_ROOT))

from experiments.common.data_loader import load_npz


EXPERIMENT_ROOT = PROFILING_BATCH_ROOT / "swarm_sense" / "experiments"


def _run_cmd(cmd: List[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        capture_output=True,
        cwd=cwd,
    )


def _load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    return cfg


def _resolve_env_vars(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve environment variable placeholders in config.

    If dataset.npz_path is null, checks SWARM_SENSE_UCI_HAR_PATH and
    SWARM_SENSE_WISDM_PATH env vars and substitutes the first one found.
    Also resolves ${ENV_VAR} patterns in string values.
    """
    import os

    cfg = dict(cfg)  # shallow copy

    # Resolve npz_path null → env var
    npz_path = cfg.get("dataset", {}).get("npz_path")
    if npz_path is None:
        for env_var in ["SWARM_SENSE_UCI_HAR_PATH", "SWARM_SENSE_WISDM_PATH"]:
            val = os.environ.get(env_var)
            if val:
                cfg["dataset"] = dict(cfg.get("dataset", {}))
                cfg["dataset"]["npz_path"] = val
                cfg["_resolved_from_env"] = env_var
                break

    # Resolve ${ENV_VAR} patterns in string values
    def _sub_env(s):
        if isinstance(s, str) and s.startswith("${") and s.endswith("}"):
            env_name = s[2:-1]
            return os.environ.get(env_name, s)
        return s

    def _walk(obj):
        if isinstance(obj, dict):
            return {k: _walk(_sub_env(v)) if isinstance(v, str) else _walk(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_walk(_sub_env(item) if isinstance(item, str) else _walk(item)) for item in obj]
        return obj

    return _walk(cfg)


def _validate_config(cfg: Dict[str, Any], require_npz: bool = True) -> None:
    """Validate config. If require_npz=True, npz_path must be a non-null path."""
    required = ["experiment", "dataset", "models", "training"]
    for key in required:
        if key not in cfg:
            raise ValueError(f"Config missing required key: {key}")
    if "npz_path" not in cfg["dataset"]:
        raise ValueError("Config missing dataset.npz_path")
    npz_path = cfg["dataset"]["npz_path"]
    if require_npz and not npz_path:
        env_vars = ["SWARM_SENSE_UCI_HAR_PATH", "SWARM_SENSE_WISDM_PATH"]
        raise ValueError(
            f"dataset.npz_path is null. "
            f"Set one of these env vars before running:\n"
            + "\n".join(f"  export {v}=/path/to/dataset" for v in env_vars)
        )


def _print_plan(cfg: Dict[str, Any], out_dir: Path) -> None:
    print("=" * 60)
    name = cfg.get('experiment', {}).get('name', 'unnamed')
    print(f"Phase 2 Batch Profiling — DRY RUN: {name}")
    print("=" * 60)
    print(f"Config:     {name}")
    print(f"NPZ path:   {cfg['dataset']['npz_path']}")
    print(f"Output:     {out_dir}")
    print(f"Seed:      {cfg.get('experiment', {}).get('seed', 42)}")
    print(f"Epochs:    {cfg['training'].get('epochs', 1)}")
    resolved_from = cfg.get("_resolved_from_env")
    if resolved_from:
        print(f"Env var:   {resolved_from} (auto-resolved)")
    print()
    print("Runs planned:")
    n = 0
    for model in cfg["models"]:
        reps = cfg.get("representations", ["label_only"])
        for rep in reps:
            n += 1
            print(f"  {n:3d}. model={model} representation={rep}")
    print()
    print(f"Total: {n} run(s)")
    print()


def _check_npz(npz_path: Path) -> Dict[str, Any]:
    """Load and validate NPZ before running."""
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ not found: {npz_path}")
    data = load_npz(npz_path)
    info = {
        "shape": data.X.shape,
        "num_classes": int(data.y.max() + 1),
        "splits": {},
    }
    for split in ["train", "val", "test"]:
        mask = data.split == split
        info["splits"][split] = int(mask.sum())
    return info


def _run_single(
    cfg: Dict[str, Any],
    model: str,
    representation: str,
    out_run_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run a single (model, representation) experiment.

    Returns a dict with run metadata and paths.
    """
    epochs = cfg["training"].get("epochs", 1)
    seed = cfg.get("experiment", {}).get("seed", 42)
    npz_path = Path(cfg["dataset"]["npz_path"])

    # Build the CLI command
    if representation == "label_only" or representation.startswith("topk_logits"):
        # Use representation_rate_distortion runner
        rep_arg = representation
        top_k = 1
        if representation.startswith("topk_logits(") and "=" in representation:
            # Parse topk_logits(k=2) style
            k_str = representation.split("=")[1].rstrip(")")
            top_k = int(k_str)
            rep_arg = "topk_logits"
        cmd = [
            sys.executable, "-m",
            "swarm_sense.experiments.representation_rate_distortion.run",
            "--data", str(npz_path),
            "--model", model,
            "--epochs", str(epochs),
            "--representations", rep_arg,
            "--top-k", str(top_k),
            "--out", str(out_run_dir),
            "--seed", str(seed),
        ]
    else:
        # Use model_family runner for full_logits or embedding
        cmd = [
            sys.executable, "-m",
            "swarm_sense.experiments.model_family.run",
            "--data", str(npz_path),
            "--model", model,
            "--epochs", str(epochs),
            "--out", str(out_run_dir),
            "--seed", str(seed),
        ]

    if dry_run:
        return {
            "model": model,
            "representation": representation,
            "status": "dry_run",
            "cmd": " ".join(cmd),
            "out_dir": str(out_run_dir),
        }

    # Execute
    try:
        result = _run_cmd(cmd, cwd=PROFILING_BATCH_ROOT)
        return {
            "model": model,
            "representation": representation,
            "status": "success",
            "cmd": " ".join(cmd),
            "out_dir": str(out_run_dir),
            "stdout": result.stdout[-500:] if result.stdout else "",
        }
    except subprocess.CalledProcessError as e:
        return {
            "model": model,
            "representation": representation,
            "status": "failed",
            "cmd": " ".join(cmd),
            "out_dir": str(out_run_dir),
            "stderr": e.stderr[-500:] if e.stderr else "",
        }


def run(
    config_path: Path,
    out_dir: Path,
    dry_run: bool = False,
    execute: bool = False,
) -> Dict[str, Any]:
    cfg = _load_config(config_path)
    cfg = _resolve_env_vars(cfg)

    # In dry-run mode without npz_path, print a helpful message instead of crashing
    if dry_run and not cfg["dataset"].get("npz_path"):
        env_vars = ["SWARM_SENSE_UCI_HAR_PATH", "SWARM_SENSE_WISDM_PATH"]
        print("=" * 60)
        print("Phase 2.2 Batch Profiling — DRY RUN (env var not set)")
        print("=" * 60)
        print(f"Config:     {cfg.get('experiment', {}).get('name', 'unnamed')}")
        print(f"NPZ path:   (not set — set an env var below)")
        print(f"Output:     {out_dir}")
        print()
        print("To run with a real dataset, set one of these env vars:")
        for v in env_vars:
            print(f"  export {v}=/path/to/dataset")
        print()
        print("Example:")
        print(f"  export {env_vars[0]}=/path/to/UCI_HAR_Dataset")
        print(f"  python -m swarm_sense.experiments.profiling_batch.run \\")
        print(f"      --config {config_path} --out /tmp/phase2_2_out --dry-run")
        print()
        return {"dry_run": True, "config": str(config_path), "env_var_missing": True}

    # Validate only requires npz_path in execute mode
    _validate_config(cfg, require_npz=execute)

    npz_path = Path(cfg["dataset"]["npz_path"])

    if execute:
        # Check NPZ exists and is valid
        if not npz_path.exists():
            raise FileNotFoundError(
                f"NPZ not found: {npz_path}. "
                "Run preprocess first: python -m swarm_sense.datasets.preprocess ..."
            )
        info = _check_npz(npz_path)
        print(f"Dataset: shape={info['shape']} classes={info['num_classes']} "
              f"splits={info['splits']}", file=sys.stderr)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        _print_plan(cfg, out_dir)
        return {"dry_run": True, "config": str(config_path)}

    if not execute:
        raise ValueError("Must pass either --dry-run or --execute (or both)")

    # Run all combinations
    models = cfg["models"]
    representations = cfg.get("representations", ["label_only"])

    results: List[Dict[str, Any]] = []
    total = len(models) * len(representations)
    run_num = 0

    start_time = datetime.now()

    for model in models:
        for rep in representations:
            run_num += 1
            run_dir = out_dir / f"run_{run_num:03d}_{model}_{rep}"
            print(f"[{run_num}/{total}] {model} + {rep} → {run_dir.name}",
                  file=sys.stderr)
            res = _run_single(cfg, model, rep, run_dir, dry_run=False)
            results.append(res)
            if res["status"] == "failed":
                print(f"  FAILED: {res.get('stderr', 'unknown error')[:200]}",
                      file=sys.stderr)

    elapsed = (datetime.now() - start_time).total_seconds()

    # Write summary
    summary = {
        "config": str(config_path),
        "dataset": str(npz_path),
        "models": models,
        "representations": representations,
        "epochs": cfg["training"].get("epochs", 1),
        "seed": cfg.get("experiment", {}).get("seed", 42),
        "total_runs": total,
        "successful": sum(1 for r in results if r["status"] == "success"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "elapsed_seconds": elapsed,
        "runs": results,
    }

    summary_json = out_dir / "batch_summary.json"
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2)

    # Write CSV
    csv_path = out_dir / "batch_summary.csv"
    if results:
        fieldnames = ["model", "representation", "status", "out_dir"]
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    print(f"\nBatch complete: {summary['successful']}/{total} successful "
          f"in {elapsed:.1f}s", file=sys.stderr)
    print(f"Summary: {summary_json}", file=sys.stderr)

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SwarmSense Phase 2.1 batch profiling runner.",
    )
    p.add_argument(
        "--config", type=Path, required=True,
        help="Path to YAML config file describing sweep matrix",
    )
    p.add_argument(
        "--out", type=Path, required=True,
        help="Output directory for run results",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print planned runs without executing",
    )
    p.add_argument(
        "--execute", action="store_true",
        help="Execute the planned runs",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    run(
        config_path=args.config,
        out_dir=args.out,
        dry_run=args.dry_run,
        execute=args.execute,
    )


if __name__ == "__main__":
    main()
