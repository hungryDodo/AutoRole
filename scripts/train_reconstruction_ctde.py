#!/usr/bin/env python3
"""Run one frozen UCI reconstruction-CTDE seed/energy arm."""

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
from autorole.train.reconstruction_ctde import (
    ReconstructionCTDEConfig,
    train_reconstruction_ctde,
)
from autorole.train.reconstruction_ctde_contract import (
    compact_reconstruction_ctde_result,
    validate_reconstruction_ctde_parent,
)


def _contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    data = yaml.safe_load(payload) or {}
    if (
        data.get("schema") != "autorole.reconstruction-ctde-experiment"
        or data.get("schema_version") != 1
    ):
        raise ValueError("unsupported reconstruction CTDE experiment contract")
    if data.get("classification") != "exploratory_feasibility":
        raise ValueError("reconstruction CTDE v1 must remain exploratory")
    if data.get("data", {}).get("held_out_test_consulted") is not False:
        raise ValueError("reconstruction CTDE contract must prohibit test consultation")
    return data, hashlib.sha256(payload).hexdigest()


def _select_parent(contract: dict, seed: int) -> dict:
    matches = [
        row for row in contract["parents"]["checkpoints"] if int(row["seed"]) == seed
    ]
    if len(matches) != 1:
        raise ValueError(f"contract has no unique checkpoint for seed {seed}")
    return matches[0]


def _algorithm(contract: dict, seed: int, coefficient: float, profile) -> ReconstructionCTDEConfig:
    ctde = contract["ctde"]
    data = contract["data"]
    return ReconstructionCTDEConfig(
        horizon=int(ctde["horizon"]),
        parallel_envs=int(ctde["parallel_envs"]),
        updates=int(ctde["updates"]),
        ppo_epochs=int(ctde["ppo_epochs"]),
        evaluation_episodes=int(ctde["evaluation_episodes"]),
        learning_rate=float(ctde["learning_rate"]),
        gamma=float(ctde["gamma"]),
        gae_lambda=float(ctde["gae_lambda"]),
        clip_ratio=float(ctde["clip_ratio"]),
        entropy_coefficient=float(ctde["entropy_coefficient"]),
        value_coefficient=float(ctde["value_coefficient"]),
        max_grad_norm=float(ctde["max_grad_norm"]),
        beta_concentration=float(ctde["beta_concentration"]),
        role_mode=str(ctde["actor_role_mode"]),
        role_latent_dim=int(ctde["role_latent_dim"]),
        train_mask_seed=int(data["train_mask_seed_offset"]) + seed,
        validation_mask_seed=int(data["validation_mask_seed"]),
        selection_seed=int(data["selection_seed"]),
        mask_ratio=float(data["mask_ratio"]),
        block_length=int(data["block_length"]),
        mask_channel=int(data["channel"]),
        resource_coefficient=coefficient,
        resource_weights=profile.weights_uj,
        resource_normalization_reference_uj=profile.normalization_reference_uj,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/uci_ps1_reconstruction_ctde_v1.yaml"),
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resource-coefficient", type=float, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _contract(args.contract)
        if args.seed not in [int(value) for value in contract["budget"]["seeds"]]:
            raise ValueError("seed is outside the frozen experiment budget")
        coefficients = [float(value) for value in contract["resource"]["coefficients"]]
        if args.resource_coefficient not in coefficients:
            raise ValueError("resource coefficient is outside the frozen experiment budget")
        parent = _select_parent(contract, args.seed)
        checkpoint_path = Path(parent["checkpoint"])
        checkpoint_sha = sha256_file(checkpoint_path)
        if checkpoint_sha != parent["sha256"]:
            raise ValueError("checkpoint SHA-256 differs from the frozen contract")
        processed = Path(contract["data"]["processed"])
        data_sha = processed_fingerprint(processed)
        if data_sha != contract["data"]["processed_fingerprint"]:
            raise ValueError("processed fingerprint differs from the frozen contract")
        profile_path = Path(contract["resource"]["profile"])
        profile = load_energy_cost_profile(
            profile_path,
            allow_provisional=bool(contract["resource"]["allow_provisional_energy"]),
        )
        if profile.sha256 != contract["resource"]["profile_sha256"]:
            raise ValueError("energy profile SHA-256 differs from the frozen contract")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg, state = validate_reconstruction_ctde_parent(
            checkpoint,
            processed_fingerprint=data_sha,
            seed=args.seed,
        )
        algorithm = _algorithm(
            contract, args.seed, args.resource_coefficient, profile
        )
        algorithm.validate()
        plan = {
            "schema": "autorole.reconstruction-ctde-run",
            "schema_version": 1,
            "dry_run": bool(args.dry_run),
            "paper_eligible": False,
            "claim_scope": "exploratory_reconstruction_ctde_reconnect",
            "held_out_test_consulted": False,
            "contract": str(args.contract),
            "contract_sha256": contract_sha,
            "processed": str(processed),
            "processed_fingerprint": data_sha,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
            "seed": args.seed,
            "resource_coefficient": args.resource_coefficient,
            "energy_profile": profile.as_dict(),
            "algorithm": asdict(algorithm),
            "device": args.device,
            "out": str(args.out),
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return
        if args.cpu_threads <= 0:
            raise ValueError("cpu-threads must be positive")
        if str(args.device).startswith("cpu"):
            torch.set_num_threads(args.cpu_threads)
        data = load_sensor_graph(processed)
        result = train_reconstruction_ctde(
            data,
            cfg,
            state,
            algorithm,
            seed=args.seed,
            device=args.device,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        actor_path = args.out.with_suffix(".actor.pt")
        policy = result["policy"]
        actor_state = {
            name: value.detach().cpu()
            for name, value in policy.state_dict().items()
            if not name.startswith("cell.")
        }
        torch.save(
            {
                "schema": "autorole.reconstruction-ctde-actor",
                "schema_version": 1,
                "parent_checkpoint_sha256": checkpoint_sha,
                "contract_sha256": contract_sha,
                "seed": args.seed,
                "resource_coefficient": args.resource_coefficient,
                "role_mode": algorithm.role_mode,
                "actor_state": actor_state,
            },
            actor_path,
        )
        output = {
            **plan,
            "dry_run": False,
            "actor_artifact": str(actor_path),
            "actor_sha256": sha256_file(actor_path),
            "result": compact_reconstruction_ctde_result(result),
        }
        args.out.write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps({"out": str(args.out), "actor": str(actor_path)}, sort_keys=True))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
