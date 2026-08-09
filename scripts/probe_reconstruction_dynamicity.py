#!/usr/bin/env python3
"""Run the frozen deployment-mailbox dynamic-role ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.energy_cost import load_energy_cost_profile
from autorole.train.reconstruction_ctde import ReconstructionCTDEConfig
from autorole.train.reconstruction_ctde_contract import validate_reconstruction_ctde_parent
from autorole.train.reconstruction_dynamicity import (
    decide_dynamicity,
    deployment_pareto_preflight,
    evaluate_dynamicity_control,
)
from autorole.train.reconstruction_policy import ReconstructionRolePolicy


def _load_contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if (
        contract.get("schema")
        != "autorole.reconstruction-dynamicity-ablation-experiment"
        or contract.get("schema_version") != 1
    ):
        raise ValueError("unsupported reconstruction dynamicity contract")
    if contract.get("classification") != "exploratory_mechanism_ablation":
        raise ValueError("dynamicity v1 must remain exploratory")
    if contract.get("data", {}).get("held_out_test_consulted") is not False:
        raise ValueError("dynamicity contract must prohibit test consultation")
    if contract.get("budget", {}).get("seeds") != [7]:
        raise ValueError("dynamicity v1 is gated to seed 7")
    return contract, hashlib.sha256(payload).hexdigest()


def _git_state() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return commit, dirty


def _algorithm(contract: dict, profile) -> ReconstructionCTDEConfig:
    item, data = contract["algorithm"], contract["data"]
    return ReconstructionCTDEConfig(
        horizon=int(item["horizon"]),
        parallel_envs=1,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=int(item["evaluation_episodes"]),
        beta_concentration=float(item["beta_concentration"]),
        role_mode=str(item["actor_role_mode"]),
        role_latent_dim=int(item["role_latent_dim"]),
        train_mask_seed=int(data["train_mask_seed"]),
        validation_mask_seed=int(data["validation_mask_seed"]),
        selection_seed=int(data["selection_seed"]),
        mask_ratio=float(data["mask_ratio"]),
        block_length=int(data["block_length"]),
        mask_channel=int(data["channel"]),
        resource_coefficient=float(contract["resource"]["coefficient"]),
        resource_weights=profile.weights_uj,
        resource_normalization_reference_uj=profile.normalization_reference_uj,
    )


def _selected_policy(
    cfg: dict,
    state: dict,
    algorithm: ReconstructionCTDEConfig,
    actor_path: Path,
    *,
    parent_checkpoint_sha256: str,
) -> ReconstructionRolePolicy:
    policy = ReconstructionRolePolicy(
        cfg,
        role_mode=algorithm.role_mode,
        latent_dim=algorithm.role_latent_dim,
        concentration=algorithm.beta_concentration,
        state_dict=state,
    )
    artifact = torch.load(actor_path, map_location="cpu", weights_only=False)
    if (
        artifact.get("schema") != "autorole.reconstruction-counterfactual-q-actor"
        or artifact.get("seed") != 7
    ):
        raise ValueError("selected actor artifact schema or seed differs")
    if artifact.get("parent_checkpoint_sha256") != parent_checkpoint_sha256:
        raise ValueError("selected actor parent checkpoint differs")
    assert policy.gate_head is not None
    policy.gate_head.load_state_dict(
        {
            name.removeprefix("gate_head."): value
            for name, value in artifact["actor_state"].items()
        },
        strict=True,
    )
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(
            "configs/experiments/uci_ps1_reconstruction_dynamicity_ablation_v1.yaml"
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _load_contract(args.contract)
        commit, dirty = _git_state()
        parent = contract["parent"]
        data_cfg = contract["data"]
        resource = contract["resource"]
        checkpoint_path = Path(parent["checkpoint"])
        actor_path = Path(parent["selected_actor"])
        result_path = Path(parent["selected_actor_result"])
        for path, expected in (
            (checkpoint_path, parent["checkpoint_sha256"]),
            (actor_path, parent["selected_actor_sha256"]),
            (result_path, parent["selected_actor_result_sha256"]),
        ):
            if sha256_file(path) != expected:
                raise ValueError(f"frozen parent SHA-256 differs: {path}")
        prior = json.loads(result_path.read_text(encoding="utf-8"))
        if prior.get("actor_sha256") != parent["selected_actor_sha256"]:
            raise ValueError("selected actor result lineage differs")
        processed = Path(data_cfg["processed"])
        data_sha = processed_fingerprint(processed)
        if data_sha != data_cfg["processed_fingerprint"]:
            raise ValueError("dynamicity processed fingerprint differs")
        profile = load_energy_cost_profile(
            resource["profile"],
            allow_provisional=bool(resource["allow_provisional_energy"]),
        )
        if profile.sha256 != resource["profile_sha256"]:
            raise ValueError("dynamicity energy profile differs")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg, state = validate_reconstruction_ctde_parent(
            checkpoint, processed_fingerprint=data_sha, seed=7
        )
        if int(cfg["graph"]["max_neighbors"]) != int(data_cfg["graph_max_neighbors"]):
            raise ValueError("graph neighbor limit differs from dynamicity contract")
        if int(cfg["hardware"]["max_mailbox_neighbors"]) != int(
            data_cfg["hardware_mailbox_slots"]
        ):
            raise ValueError("hardware mailbox capacity differs from dynamicity contract")
        algorithm = _algorithm(contract, profile)
        algorithm.validate()
        plan = {
            "schema": "autorole.reconstruction-dynamicity-ablation-run",
            "schema_version": 1,
            "dry_run": bool(args.dry_run),
            "paper_eligible": False,
            "held_out_test_consulted": False,
            "contract": str(args.contract),
            "contract_sha256": contract_sha,
            "git_commit": commit,
            "git_dirty": dirty,
            "processed_fingerprint": data_sha,
            "selected_actor_sha256": parent["selected_actor_sha256"],
            "energy_profile": profile.as_dict(),
            "source_sha256": {
                path: sha256_file(Path(path))
                for path in (
                    "src/autorole/sim/parallel_env.py",
                    "src/autorole/train/reconstruction_ctde.py",
                    "src/autorole/train/reconstruction_dynamicity.py",
                    "scripts/probe_reconstruction_dynamicity.py",
                )
            },
            "device": args.device,
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2, sort_keys=True))
            return
        if dirty:
            raise ValueError("dynamicity evidence run requires a clean worktree")
        device = torch.device(args.device)
        data = load_sensor_graph(processed)
        warm = ReconstructionRolePolicy(
            cfg,
            role_mode=algorithm.role_mode,
            latent_dim=algorithm.role_latent_dim,
            concentration=algorithm.beta_concentration,
            state_dict=state,
        ).to(device)
        selected = _selected_policy(
            cfg,
            state,
            algorithm,
            actor_path,
            parent_checkpoint_sha256=parent["checkpoint_sha256"],
        ).to(device)
        eval_seed = int(contract["algorithm"]["evaluation_episode_seed_offset"]) + 7
        common = dict(
            data=data,
            cfg=cfg,
            algorithm=algorithm,
            split="val",
            seed=eval_seed,
            episodes=algorithm.evaluation_episodes,
            device=device,
            expected_mailbox_slots=int(data_cfg["hardware_mailbox_slots"]),
        )
        reports = {
            "warm_initial": evaluate_dynamicity_control(
                warm, control="full_dynamic", constants=None, **common
            ),
            "full_dynamic": evaluate_dynamicity_control(
                selected, control="full_dynamic", constants=None, **common
            ),
        }
        gate = contract["acceptance"]
        preflight = deployment_pareto_preflight(
            reports, strict_tolerance=float(gate["strict_tolerance"])
        )
        calibration = None
        if preflight["passed"]:
            calibration_seed = int(contract["algorithm"]["calibration_episode_seed_offset"]) + 7
            calibration = evaluate_dynamicity_control(
                selected,
                data,
                cfg,
                algorithm,
                split="train",
                seed=calibration_seed,
                episodes=int(contract["algorithm"]["calibration_episodes"]),
                control="full_dynamic",
                constants=None,
                device=device,
                expected_mailbox_slots=int(data_cfg["hardware_mailbox_slots"]),
            )
            constants = np.asarray(calibration["realized_action_rates"], dtype=np.float32)
            reports["train_rate_constant"] = evaluate_dynamicity_control(
                selected,
                control="train_rate_constant",
                constants=constants,
                **common,
            )
            reports["node_permuted"] = evaluate_dynamicity_control(
                selected, control="node_permuted", constants=None, **common
            )
            decision = decide_dynamicity(
                reports,
                energy_relative_tolerance=float(gate["control_energy_relative_tolerance"]),
                rmse_relative_improvement_min=float(
                    gate["full_dynamic_relative_rmse_improvement_min"]
                ),
                paired_wins_min=int(gate["paired_episode_wins_min"]),
                required_paired_episodes=int(gate["required_paired_episodes"]),
                strict_tolerance=float(gate["strict_tolerance"]),
            )
        else:
            decision = preflight
        result = {"calibration": calibration, "reports": reports, "decision": decision}
        result_sha = hashlib.sha256(
            json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        output = {**plan, "dry_run": False, "result_sha256": result_sha, "result": result}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "result_sha256": result_sha,
                    "decision": decision,
                },
                sort_keys=True,
            )
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
