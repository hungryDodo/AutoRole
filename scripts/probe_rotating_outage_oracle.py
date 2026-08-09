#!/usr/bin/env python3
"""Run the frozen Intel rotating-outage task-information gate."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.rotating_outage_oracle import (
    RotatingOutageOracleConfig,
    run_rotating_outage_oracle,
)


def _contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if (
        contract.get("schema") != "autorole.rotating-outage-oracle-experiment"
        or contract.get("schema_version") != 1
    ):
        raise ValueError("unsupported rotating-outage oracle contract")
    if contract.get("classification") != "exploratory_task_information_gate":
        raise ValueError("rotating-outage oracle must remain exploratory")
    if contract.get("data", {}).get("held_out_test_consulted") is not False:
        raise ValueError("rotating-outage contract must prohibit test consultation")
    if contract.get("budget", {}).get("seeds") != [71]:
        raise ValueError("rotating-outage v1 is gated to seed 71")
    return contract, hashlib.sha256(payload).hexdigest()


def _config(contract: dict) -> RotatingOutageOracleConfig:
    outage = contract["outage"]
    acceptance = contract["acceptance"]
    return RotatingOutageOracleConfig(
        channel=int(contract["data"]["channel"]),
        horizon=int(outage["horizon"]),
        outage_fraction=float(outage["outage_fraction"]),
        reporter_count=int(outage["reporter_count"]),
        seed=int(outage["generator_seed"]),
        train_windows=int(outage["train_windows"]),
        validation_blocks=int(outage["validation_blocks"]),
        validation_windows_per_block=int(outage["validation_windows_per_block"]),
        static_relative_gain_min=float(
            acceptance["static_relative_rmse_gain_over_local_min"]
        ),
        oracle_relative_gain_min=float(
            acceptance["oracle_relative_rmse_gain_over_static_min"]
        ),
        oracle_block_wins_min=int(acceptance["oracle_block_wins_min"]),
        oracle_block_relative_gain_min=float(
            acceptance["oracle_block_relative_gain_min"]
        ),
        schedule_change_fraction_min=float(
            acceptance["dynamic_schedule_change_fraction_min"]
        ),
    )


def _git_state() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    )
    return commit, dirty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/intel_rotating_outage_oracle_v1.yaml"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _contract(args.contract)
        cfg = _config(contract)
        commit, dirty = _git_state()
        processed = Path(contract["data"]["processed"])
        fingerprint = processed_fingerprint(processed)
        if fingerprint != contract["data"]["processed_fingerprint"]:
            raise ValueError("rotating-outage processed fingerprint differs")
        data = load_sensor_graph(processed)
        if data.channel_names[cfg.channel] != contract["data"]["channel_name"]:
            raise ValueError("rotating-outage channel provenance differs")
        cfg.validate(nodes=len(data.node_ids), channels=data.x.shape[2])
        plan = {
            "schema": "autorole.rotating-outage-oracle-run.v1",
            "paper_eligible": False,
            "held_out_test_consulted": False,
            "contract": str(args.contract),
            "contract_sha256": contract_sha,
            "git_commit": commit,
            "git_dirty": dirty,
            "processed_fingerprint": fingerprint,
            "config": asdict(cfg),
            "source_sha256": {
                path: sha256_file(Path(path))
                for path in (
                    "src/autorole/train/rotating_outage_oracle.py",
                    "scripts/probe_rotating_outage_oracle.py",
                )
            },
        }
        if args.dry_run:
            print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
            return
        if dirty:
            raise ValueError("rotating-outage evidence run requires a clean worktree")
        result = run_rotating_outage_oracle(data, cfg)
        result_sha = hashlib.sha256(
            json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        output = {
            **plan,
            "dry_run": False,
            "result_sha256": result_sha,
            "result": result,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "result_sha256": result_sha,
                    "decision": result["decision"],
                },
                sort_keys=True,
            )
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
