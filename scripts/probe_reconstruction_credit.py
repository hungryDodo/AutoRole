#!/usr/bin/env python3
"""Run the frozen paired-intervention reconstruction credit probe."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.energy_cost import load_energy_cost_profile
from autorole.train.reconstruction_credit_probe import (
    PairedGateProbeConfig,
    run_credit_probe_matrix,
)
from autorole.train.reconstruction_ctde_contract import (
    validate_reconstruction_ctde_parent,
)
from autorole.train.reconstruction_policy import ReconstructionRolePolicy


def _load_contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if (
        contract.get("schema") != "autorole.reconstruction-credit-probe"
        or contract.get("schema_version") != 1
    ):
        raise ValueError("unsupported reconstruction credit-probe contract")
    if contract.get("classification") != "exploratory_mechanism_diagnostic":
        raise ValueError("reconstruction credit probe must remain exploratory")
    if contract.get("paper_eligible") is not False:
        raise ValueError("reconstruction credit probe cannot be paper eligible")
    if contract.get("data", {}).get("held_out_test_consulted") is not False:
        raise ValueError("reconstruction credit probe must prohibit test consultation")
    if contract.get("data", {}).get("split") != "val":
        raise ValueError("reconstruction credit probe must use validation only")
    return contract, hashlib.sha256(payload).hexdigest()


def _probe_config(contract: dict, profile) -> PairedGateProbeConfig:
    probe = contract["probe"]
    data = contract["data"]
    return PairedGateProbeConfig(
        horizon=int(probe["horizon"]),
        episodes=int(probe["episodes"]),
        validation_mask_seed=int(data["validation_mask_seed"]),
        selection_seed=int(data["selection_seed"]),
        mask_ratio=float(data["mask_ratio"]),
        block_length=int(data["block_length"]),
        resource_coefficient=float(probe["resource_coefficient"]),
        resource_weights=profile.weights_uj,
        resource_normalization_reference_uj=profile.normalization_reference_uj,
        mask_channel=int(data["channel"]),
        episode_seed_offset=int(probe["episode_seed_offset"]),
        low_gate=float(probe["low_gate"]),
        high_gate=float(probe["high_gate"]),
    )


def _canonical(payload: dict) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/uci_ps1_reconstruction_credit_probe_v1.yaml"),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _load_contract(args.contract)
        parent = contract["parent"]
        seed = int(parent["seed"])
        checkpoint_path = Path(parent["checkpoint"])
        checkpoint_sha = sha256_file(checkpoint_path)
        if checkpoint_sha != parent["sha256"]:
            raise ValueError("credit-probe checkpoint SHA-256 differs from contract")
        processed = Path(contract["data"]["processed"])
        data_sha = processed_fingerprint(processed)
        if data_sha != contract["data"]["processed_fingerprint"]:
            raise ValueError("credit-probe processed fingerprint differs from contract")
        profile_path = Path(contract["resource"]["profile"])
        profile = load_energy_cost_profile(
            profile_path,
            allow_provisional=bool(contract["resource"]["allow_provisional_energy"]),
        )
        if profile.sha256 != contract["resource"]["profile_sha256"]:
            raise ValueError("credit-probe energy profile SHA-256 differs from contract")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg, state = validate_reconstruction_ctde_parent(
            checkpoint, processed_fingerprint=data_sha, seed=seed
        )
        probe = _probe_config(contract, profile)
        probe.validate()
        repeats = int(contract["probe"]["repeat_count"])
        if repeats != 2:
            raise ValueError("credit-probe v1 requires exactly two deterministic repeats")
        coordinate_count = int(cfg["data"]["num_nodes"]) * 5
        plan = {
            "schema": "autorole.reconstruction-credit-probe-run",
            "schema_version": 1,
            "dry_run": bool(args.dry_run),
            "paper_eligible": False,
            "held_out_test_consulted": False,
            "contract": str(args.contract),
            "contract_sha256": contract_sha,
            "processed": str(processed),
            "processed_fingerprint": data_sha,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
            "energy_profile_sha256": profile.sha256,
            "seed": seed,
            "coordinate_count": coordinate_count,
            "repeat_count": repeats,
            "probe": asdict(probe),
            "device": args.device,
            "out": str(args.out),
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return
        if args.cpu_threads <= 0:
            raise ValueError("cpu-threads must be positive")
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if args.device.startswith("cpu"):
            torch.set_num_threads(args.cpu_threads)
        data = load_sensor_graph(processed)
        policy = ReconstructionRolePolicy(
            cfg,
            role_mode="direct",
            latent_dim=5,
            concentration=float(contract["probe"]["beta_concentration"]),
            state_dict=state,
        ).to(torch.device(args.device))
        acceptance = contract["acceptance"]
        results = [
            run_credit_probe_matrix(
                policy,
                data,
                cfg,
                probe,
                device=args.device,
                delivery_delta_min_episodes=int(
                    acceptance["message_or_communication_delivery_delta_min_episodes"]
                ),
                other_node_mae_delta_min=float(
                    acceptance["message_other_node_median_absolute_mae_delta_min"]
                ),
            )
            for _ in range(repeats)
        ]
        canonical = [_canonical(result) for result in results]
        if canonical[0] != canonical[1]:
            raise RuntimeError("credit-probe repeat summaries are not byte-identical")
        result_sha = hashlib.sha256(canonical[0]).hexdigest()
        output = {
            **plan,
            "dry_run": False,
            "repeat_byte_identical": True,
            "result_sha256": result_sha,
            "result": results[0],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "decision": results[0]["decision"],
                    "result_sha256": result_sha,
                },
                sort_keys=True,
            )
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
