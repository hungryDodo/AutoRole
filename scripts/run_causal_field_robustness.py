#!/usr/bin/env python3
"""Run and aggregate a multi-seed causal-field robustness matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.sim.causal_field_benchmark import (  # noqa: E402
    BASELINE_POLICIES,
    CausalFieldConfig,
    run_causal_field_benchmark,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _horizon(value: int | str) -> int | str:
    if value == "adaptive":
        return value
    result = int(value)
    if result not in (0, 1, 2, 3):
        raise ValueError("horizons must be 0/1/2/3/adaptive")
    return result


def _matrix(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "node_count": int(node_count),
            "horizon": _horizon(horizon),
            "topology": str(topology),
            "drop_probability": float(drop_probability),
            "seed": int(seed),
        }
        for node_count in config["node_counts"]
        for horizon in config["horizons"]
        for topology in config["topologies"]
        for drop_probability in config["drop_probabilities"]
        for seed in config["seeds"]
    ]


def _aggregate(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[object, ...], list[dict[str, Any]]] = {}
    for run in runs:
        cfg = run["config"]
        for policy, row in run["summary"].items():
            key = (
                cfg["node_count"],
                str(cfg["horizon"]),
                cfg["topology"],
                cfg["drop_probability"],
                policy,
            )
            grouped.setdefault(key, []).append(row)
    result = []
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        node_count, horizon, topology, drop_probability, policy = key
        losses = np.asarray([row["mean_localization_error"] for row in rows])
        tx = np.asarray([row["network"]["tx_byte_hops"] for row in rows])
        listening = np.asarray([row["network"]["rx_listening_us"] for row in rows])
        delivery = np.asarray([row["delivery_fraction"] for row in rows])
        latency = np.asarray([row["network"]["latency_p95_us"] for row in rows])
        result.append(
            {
                "node_count": node_count,
                "horizon": "adaptive" if horizon == "adaptive" else int(horizon),
                "topology": topology,
                "drop_probability": drop_probability,
                "policy": policy,
                "seeds": len(rows),
                "loss_mean": float(losses.mean()),
                "loss_std": float(losses.std(ddof=0)),
                "delivery_mean": float(delivery.mean()),
                "tx_byte_hops_mean": float(tx.mean()),
                "rx_listening_us_mean": float(listening.mean()),
                "latency_p95_us_mean": float(latency.mean()),
            }
        )
    return result


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    args = _parser().parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if tuple(config["policies"]) != BASELINE_POLICIES:
        raise ValueError(f"policies must be exactly {BASELINE_POLICIES}")
    matrix = _matrix(config)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "cells": len(matrix), "matrix": matrix}, sort_keys=True))
        return 0
    runs = []
    for cell in matrix:
        benchmark_config = CausalFieldConfig(
            node_count=cell["node_count"],
            steps=int(config["steps"]),
            horizon=cell["horizon"],
            topology=cell["topology"],
            seed=cell["seed"],
            drop_probability=cell["drop_probability"],
        )
        runs.append(run_causal_field_benchmark(benchmark_config))
    document = {
        "schema": "autorole.scalable-causal-field.robustness-exploration.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_id": config["contract_id"],
        "config": _display_path(args.config),
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, text=True, capture_output=True
        ).stdout.strip(),
        "seeds": config["seeds"],
        "command": " ".join(shlex.quote(item) for item in sys.argv),
        "summary": _aggregate(runs),
        "raw_results": runs,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(matrix), "summary_rows": len(document["summary"]), "output": str(args.output_json)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
