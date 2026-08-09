#!/usr/bin/env python3
"""Run the frozen deployment-mailbox exact/soft gradient ranking probe."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.train.checkpoints import processed_fingerprint, sha256_file
from autorole.train.energy_cost import load_energy_cost_profile
from autorole.train.reconstruction_counterfactual import CounterfactualCTDEConfig
from autorole.train.reconstruction_ctde_contract import validate_reconstruction_ctde_parent
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.reconstruction_soft_ranking import (
    SoftRankingConfig,
    exact_gate_intervention_pairs,
    run_soft_gradient_ranking,
)
from autorole.train.reconstruction_soft_parity import validate_runtime_forward_parity
from autorole.train.replay_policy import trainable_parameter_fingerprint


def _contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if (
        contract.get("schema") != "autorole.reconstruction-soft-ranking-experiment"
        or contract.get("schema_version") != 2
    ):
        raise ValueError("unsupported reconstruction soft-ranking contract")
    if contract.get("paper_eligible") is not False:
        raise ValueError("soft-ranking probe must remain exploratory")
    if contract.get("data", {}).get("held_out_test_consulted") is not False:
        raise ValueError("soft-ranking contract must prohibit test consultation")
    if contract["budget"] != {
        "arms": 1,
        "temperature_values": [0.1],
        "midpoint_values": [0.5],
        "no_threshold_coordinate_episode_or_temperature_extension": True,
    }:
        raise ValueError("soft-ranking budget differs from frozen single arm")
    item = contract["interventions"]
    expected = {
        "horizon": 16,
        "episodes": 8,
        "episode_seed_offset": 500000,
        "coordinate_source": "frozen_stratified_nodes_cross_communication_and_message",
        "node_indices": [0, 3, 7, 11, 15],
        "coordinate_count": 10,
        "allowed_gates": ["communication", "message"],
        "low_gate_value": 0.0,
        "high_gate_value": 1.0,
        "persistent_midpoint_value": 0.5,
        "threshold_temperature": 0.1,
        "runtime_parity_steps": 8,
        "return_gamma": 0.97,
        "hold_other_coordinates": "deterministic_gate_mean",
        "objective": "negative_masked_mae_minus_normalized_realized_action_energy",
        "fault_model": "zero_loss_zero_delay_connected",
        "mailbox_slots": 6,
        "graph_max_neighbors": 4,
    }
    if any(item.get(key) != value for key, value in expected.items()):
        raise ValueError("soft-ranking implementation contract differs")
    for source, expected_sha in contract["lineage"]["source_sha256"].items():
        if sha256_file(source) != expected_sha:
            raise ValueError(f"soft-ranking lineage source changed: {source}")
    return contract, hashlib.sha256(payload).hexdigest()


def _configs(contract: dict, profile) -> tuple[CounterfactualCTDEConfig, SoftRankingConfig]:
    data = contract["data"]
    parent = contract["parent"]
    item = contract["interventions"]
    acceptance = contract["acceptance"]
    algorithm = CounterfactualCTDEConfig(
        horizon=int(item["horizon"]),
        parallel_envs=1,
        updates=1,
        ppo_epochs=1,
        evaluation_episodes=int(item["episodes"]),
        gamma=float(item["return_gamma"]),
        beta_concentration=float(parent["beta_concentration"]),
        role_mode=str(parent["actor_role_mode"]),
        role_latent_dim=int(parent["role_latent_dim"]),
        validation_mask_seed=int(data["validation_mask_seed"]),
        selection_seed=int(data["selection_seed"]),
        mask_ratio=float(data["mask_ratio"]),
        block_length=int(data["block_length"]),
        mask_channel=int(data["channel"]),
        resource_coefficient=float(contract["resource"]["coefficient"]),
        resource_weights=profile.weights_uj,
        resource_normalization_reference_uj=profile.normalization_reference_uj,
    )
    ranking = SoftRankingConfig(
        horizon=int(item["horizon"]),
        episodes=int(item["episodes"]),
        episode_seed_offset=int(item["episode_seed_offset"]),
        persistent_gate_value=float(item["persistent_midpoint_value"]),
        temperature=float(item["threshold_temperature"]),
        gamma=float(item["return_gamma"]),
        minimum_usable_pairs=int(acceptance["minimum_usable_pairs"]),
        minimum_sample_sign_agreement=float(acceptance["minimum_sample_sign_agreement"]),
        minimum_spearman_rank=float(acceptance["minimum_spearman_rank"]),
        minimum_coordinate_median_sign_agreement=float(
            acceptance["minimum_coordinate_median_sign_agreement"]
        ),
        delta_epsilon=float(acceptance["actual_delta_epsilon"]),
    )
    algorithm.validate()
    ranking.validate()
    return algorithm, ranking


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/uci_ps1_reconstruction_soft_ranking_v2.yaml"),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _contract(args.contract)
        data_path = Path(contract["data"]["processed"])
        data_sha = processed_fingerprint(data_path)
        if data_sha != contract["data"]["processed_fingerprint"]:
            raise ValueError("soft-ranking processed fingerprint differs")
        profile = load_energy_cost_profile(
            contract["resource"]["profile"],
            allow_provisional=bool(contract["resource"]["allow_provisional_energy"]),
        )
        if profile.sha256 != contract["resource"]["profile_sha256"]:
            raise ValueError("soft-ranking energy profile SHA-256 differs")
        checkpoint_path = Path(contract["parent"]["checkpoint"])
        if sha256_file(checkpoint_path) != contract["parent"]["sha256"]:
            raise ValueError("soft-ranking checkpoint SHA-256 differs")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        seed = int(contract["data"]["selection_seed"])
        cfg, state = validate_reconstruction_ctde_parent(
            checkpoint, processed_fingerprint=data_sha, seed=seed
        )
        item = contract["interventions"]
        if int(cfg["graph"]["max_neighbors"]) != int(item["graph_max_neighbors"]):
            raise ValueError("soft-ranking graph capacity differs")
        if int(cfg["hardware"]["max_mailbox_neighbors"]) != int(item["mailbox_slots"]):
            raise ValueError("soft-ranking deployment mailbox capacity differs")
        algorithm, ranking = _configs(contract, profile)
        policy = ReconstructionRolePolicy(
            cfg,
            role_mode=algorithm.role_mode,
            latent_dim=algorithm.role_latent_dim,
            concentration=algorithm.beta_concentration,
            state_dict=state,
        ).to(args.device)
        policy.eval()
        data = load_sensor_graph(data_path)
        coordinates = [
            (node, gate)
            for node in item["node_indices"]
            for gate in item["allowed_gates"]
        ]
        if len(coordinates) != int(item["coordinate_count"]):
            raise ValueError("soft-ranking coordinate count differs")
        parity = validate_runtime_forward_parity(
            policy,
            data,
            cfg,
            algorithm,
            ranking,
            steps=int(item["runtime_parity_steps"]),
            device=args.device,
        )
        plan = {
            "schema": "autorole.reconstruction-soft-ranking-run",
            "schema_version": 2,
            "dry_run": bool(args.dry_run),
            "paper_eligible": False,
            "held_out_test_consulted": False,
            "contract_sha256": contract_sha,
            "checkpoint_sha256": contract["parent"]["sha256"],
            "processed_fingerprint": data_sha,
            "energy_profile_sha256": profile.sha256,
            "actor_fingerprint": trainable_parameter_fingerprint(policy),
            "mailbox_slots": int(item["mailbox_slots"]),
            "coordinate_count": len(coordinates),
            "pair_count": len(coordinates) * ranking.episodes,
            "runtime_forward_parity": parity,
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
        exact = exact_gate_intervention_pairs(
            policy,
            data,
            cfg,
            algorithm,
            ranking,
            coordinates=coordinates,
            device=args.device,
        )
        if len(exact) != plan["pair_count"] or any(
            row["mailbox_slots"] != plan["mailbox_slots"] for row in exact
        ):
            raise RuntimeError("soft-ranking exact pair identity differs")
        result = run_soft_gradient_ranking(
            policy, data, cfg, algorithm, ranking, exact_pairs=exact, device=args.device
        )
        output = {**plan, "dry_run": False, "result": result}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"out": str(args.out), "decision": result["decision"]}, sort_keys=True))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
