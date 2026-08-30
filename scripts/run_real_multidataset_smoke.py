#!/usr/bin/env python3
"""Run the real-data heterogeneous pretraining smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.real_multidataset_smoke import (
    DEFAULT_REAL_SOURCES,
    materialize_real_batches,
    run_matched_update_analysis,
)


def _load_config(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "contract_id",
        "seed",
        "updates",
        "validation_batches",
        "sequence_length",
        "batch_size",
        "mask_ratio",
        "hidden_dim",
        "learning_rate",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"config is missing required keys: {missing}")
    return payload


def _commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config = _load_config(args.config)
        sources = {
            name: Path(path)
            for name, path in config.get("sources", DEFAULT_REAL_SOURCES).items()
        }
        batches = materialize_real_batches(
            sources,
            updates=1 if args.dry_run else int(config["updates"]),
            validation_batches=1 if args.dry_run else int(config["validation_batches"]),
            sequence_length=int(config["sequence_length"]),
            batch_size=int(config["batch_size"]),
            mask_ratio=float(config["mask_ratio"]),
            seed=int(config["seed"]),
        )
        result: dict[str, object] = {
            "contract_id": config["contract_id"],
            "config": str(args.config),
            "commit": _commit(),
            "seed": int(config["seed"]),
            "device": args.device,
            "dry_run": args.dry_run,
            "microbatch": {
                "batch_size": int(config["batch_size"]),
                "sequence_length": int(config["sequence_length"]),
                "time_steps": int(config["batch_size"]) * int(config["sequence_length"]),
                "tasks": ["masked_reconstruction", "next_window_forecast"],
            },
            "sources": batches.source_stats,
        }
        if not args.dry_run:
            result["analysis"] = run_matched_update_analysis(
                batches,
                hidden_dim=int(config["hidden_dim"]),
                learning_rate=float(config["learning_rate"]),
                seed=int(config["seed"]),
                device=args.device,
            )
            output = args.out
            if output is None:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                output = ROOT / "runs" / "real_multidataset_smoke" / stamp / "result.json"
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
