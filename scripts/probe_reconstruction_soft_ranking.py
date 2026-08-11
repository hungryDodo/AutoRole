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


_HISTORICAL_CONTRACT = "configs/experiments/uci_ps1_reconstruction_soft_ranking_v2.yaml"
_HISTORICAL_CONTRACT_SHA256 = (
    "a01865025dd563e9ce52e882323711cf6a01d78e6737ac89f6ac0094d7a1dfd7"
)
_HISTORICAL_RESULT = (
    "runs/reconstruction_ctde/_exploratory/"
    "uci_ps1_soft_ranking_mailbox6_v2_seed7.json"
)
_HISTORICAL_RESULT_SHA256 = (
    "52adc63f9ab0abe66411d0cddff327147318f90804858c471ae32daa30de84d5"
)
_SELF_SOURCE = "scripts/probe_reconstruction_soft_ranking.py"
_SELF_SHA_SENTINEL = "<CURRENT_SCRIPT_SHA256>"
_CURRENT_TREE_PLAN_CANONICAL_SHA256 = (
    "785555c76b9d23a7f9b6781aea60767d7c02d998462387f06bddc9c87c47f188"
)
_CURRENT_TREE_PLAN_KEYS = {
    "schema",
    "schema_version",
    "plan_id",
    "classification",
    "paper_eligible",
    "lifecycle",
    "hypothesis",
    "data",
    "parent",
    "resource",
    "interventions",
    "acceptance",
    "budget",
    "lineage",
    "retention",
}
_CURRENT_TREE_SECTION_KEYS = {
    "lifecycle": {
        "execute_authorized",
        "historical_contract",
        "historical_contract_sha256",
        "historical_result",
        "historical_result_sha256",
        "historical_result_status",
        "current_tree_reuse_status",
    },
    "hypothesis": {"statement", "falsifier"},
    "data": {
        "processed",
        "processed_fingerprint",
        "split",
        "channel",
        "mask_ratio",
        "block_length",
        "validation_mask_seed",
        "selection_seed",
        "held_out_test_consulted",
    },
    "parent": {
        "checkpoint",
        "sha256",
        "actor",
        "actor_role_mode",
        "role_latent_dim",
        "beta_concentration",
        "freeze_cell_and_task_message_content",
    },
    "resource": {
        "profile",
        "profile_sha256",
        "allow_provisional_energy",
        "coefficient",
    },
    "interventions": {
        "horizon",
        "episodes",
        "episode_seed_offset",
        "coordinate_source",
        "node_indices",
        "coordinate_count",
        "allowed_gates",
        "low_gate_value",
        "high_gate_value",
        "persistent_midpoint_value",
        "threshold_temperature",
        "runtime_parity_steps",
        "return_gamma",
        "hold_other_coordinates",
        "objective",
        "fault_model",
        "mailbox_slots",
        "graph_max_neighbors",
    },
    "acceptance": {
        "minimum_usable_pairs",
        "actual_delta_epsilon",
        "minimum_sample_sign_agreement",
        "minimum_spearman_rank",
        "minimum_coordinate_median_sign_agreement",
        "require_all_finite",
        "require_exact_pair_key_identity",
        "require_low_high_schedule_identity",
        "require_forward_parity_tests",
        "prohibit_test_split",
    },
    "budget": {
        "arms",
        "temperature_values",
        "midpoint_values",
        "no_threshold_coordinate_episode_or_temperature_extension",
    },
    "lineage": {"source_sha256"},
    "retention": {"output", "retain", "delete"},
}
_CURRENT_TREE_SOURCES = {
    "src/autorole/sim/parallel_env.py",
    "src/autorole/train/reconstruction_soft_ranking.py",
    "src/autorole/train/reconstruction_soft_parity.py",
    "src/autorole/train/soft_role_transition.py",
    "src/autorole/train/soft_duty_scheduler.py",
    _SELF_SOURCE,
}


def _require_exact_keys(value: object, expected: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"soft-ranking current-tree contract {label} keys differ")
    return value


def _canonical_plan_sha256(contract: dict) -> str:
    normalized = json.loads(json.dumps(contract))
    normalized["lineage"]["source_sha256"][_SELF_SOURCE] = _SELF_SHA_SENTINEL
    payload = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _validate_current_tree_schema(contract: dict) -> None:
    _require_exact_keys(contract, _CURRENT_TREE_PLAN_KEYS, "top-level")
    for section, keys in _CURRENT_TREE_SECTION_KEYS.items():
        _require_exact_keys(contract.get(section), keys, section)
    sources = _require_exact_keys(
        contract["lineage"].get("source_sha256"),
        _CURRENT_TREE_SOURCES,
        "lineage.source_sha256",
    )
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in sources.values()
    ):
        raise ValueError("soft-ranking current-tree source SHA-256 differs")
    if _canonical_plan_sha256(contract) != _CURRENT_TREE_PLAN_CANONICAL_SHA256:
        raise ValueError("soft-ranking current-tree canonical contract differs")


def _validate_lifecycle(contract: dict, *, dry_run: bool) -> bool:
    schema = contract.get("schema")
    version = contract.get("schema_version")
    if schema == "autorole.reconstruction-soft-ranking-experiment" and version == 2:
        if not dry_run:
            raise ValueError("historical soft-ranking v2 is closed and cannot be rerun")
        return False
    if schema != "autorole.reconstruction-soft-ranking-dry-plan" or version != 1:
        raise ValueError("unsupported reconstruction soft-ranking contract")
    if not dry_run:
        raise ValueError("soft-ranking current-tree plan is dry-run only")
    _validate_current_tree_schema(contract)
    expected = {
        "execute_authorized": False,
        "historical_contract": _HISTORICAL_CONTRACT,
        "historical_contract_sha256": _HISTORICAL_CONTRACT_SHA256,
        "historical_result": _HISTORICAL_RESULT,
        "historical_result_sha256": _HISTORICAL_RESULT_SHA256,
        "historical_result_status": "retained_negative",
        "current_tree_reuse_status": "invalid_source_lineage",
    }
    if contract.get("lifecycle") != expected:
        raise ValueError("soft-ranking current-tree lifecycle differs")
    if sha256_file(expected["historical_contract"]) != expected["historical_contract_sha256"]:
        raise ValueError("historical soft-ranking contract changed")
    return True


def _contract(path: Path, *, dry_run: bool) -> tuple[dict, str, bool]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    current_tree_plan = _validate_lifecycle(contract, dry_run=dry_run)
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
    return contract, hashlib.sha256(payload).hexdigest(), current_tree_plan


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


def _current_tree_dry_plan(contract: dict, contract_sha: str, out: Path) -> dict:
    item = contract["interventions"]
    coordinates = len(item["node_indices"]) * len(item["allowed_gates"])
    if coordinates != int(item["coordinate_count"]):
        raise ValueError("soft-ranking coordinate count differs")
    return {
        "schema": "autorole.reconstruction-soft-ranking-dry-plan",
        "schema_version": 1,
        "dry_run": True,
        "execute_authorized": False,
        "paper_eligible": False,
        "held_out_test_consulted": False,
        "contract_sha256": contract_sha,
        "contract_canonical_sha256": _canonical_plan_sha256(contract),
        "coordinate_count": coordinates,
        "pair_count": coordinates * int(item["episodes"]),
        "mailbox_slots": int(item["mailbox_slots"]),
        "historical_experiment": dict(contract["lifecycle"]),
        "declared_bindings": {
            "checkpoint_sha256": contract["parent"]["sha256"],
            "processed_fingerprint": contract["data"]["processed_fingerprint"],
            "energy_profile_sha256": contract["resource"]["profile_sha256"],
            "source_sha256": dict(contract["lineage"]["source_sha256"]),
        },
        "access": {
            "processed_data": False,
            "checkpoint": False,
            "energy_profile": False,
            "historical_result": False,
            "runtime_parity": False,
        },
        "out": str(out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(
            "configs/experiments/uci_ps1_reconstruction_soft_ranking_dry_plan_v1.yaml"
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha, current_tree_plan = _contract(
            args.contract, dry_run=bool(args.dry_run)
        )
        if current_tree_plan:
            print(
                json.dumps(
                    _current_tree_dry_plan(contract, contract_sha, args.out),
                    indent=2,
                    sort_keys=True,
                )
            )
            return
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
            "execute_authorized": not args.dry_run,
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
