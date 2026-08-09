#!/usr/bin/env python3
"""Run the frozen seed-7 reconstruction counterfactual action-Q experiment."""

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
from autorole.train.reconstruction_action_q import validate_action_q_math_contract
from autorole.train.reconstruction_counterfactual import (
    CounterfactualCTDEConfig,
    train_reconstruction_counterfactual,
)
from autorole.train.reconstruction_ctde_contract import validate_reconstruction_ctde_parent


def _contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if (
        contract.get("schema") != "autorole.reconstruction-counterfactual-q-experiment"
        or contract.get("schema_version") != 1
    ):
        raise ValueError("unsupported reconstruction counterfactual-Q contract")
    if contract.get("classification") != "exploratory_feasibility":
        raise ValueError("counterfactual-Q v1 must remain exploratory")
    if contract.get("data", {}).get("held_out_test_consulted") is not False:
        raise ValueError("counterfactual-Q contract must prohibit test consultation")
    if contract.get("budget", {}).get("seeds") != [7]:
        raise ValueError("counterfactual-Q v1 is gated to seed 7")
    return contract, hashlib.sha256(payload).hexdigest()


def _algorithm(contract: dict, profile) -> CounterfactualCTDEConfig:
    item = contract["algorithm"]
    data = contract["data"]
    seed = int(contract["acceptance"]["seed"])
    return CounterfactualCTDEConfig(
        horizon=int(item["horizon"]),
        parallel_envs=int(item["parallel_envs"]),
        updates=int(item["updates"]),
        ppo_epochs=int(item["ppo_epochs"]),
        evaluation_episodes=int(item["evaluation_episodes"]),
        learning_rate=float(item["learning_rate"]),
        gamma=float(item["gamma"]),
        gae_lambda=float(item["gae_lambda"]),
        clip_ratio=float(item["clip_ratio"]),
        entropy_coefficient=float(item["entropy_coefficient"]),
        value_coefficient=float(item["value_coefficient"]),
        max_grad_norm=float(item["max_grad_norm"]),
        beta_concentration=float(item["beta_concentration"]),
        role_mode=str(item["actor_role_mode"]),
        role_latent_dim=int(item["role_latent_dim"]),
        train_mask_seed=int(data["train_mask_seed_offset"]) + seed,
        validation_mask_seed=int(data["validation_mask_seed"]),
        selection_seed=int(data["selection_seed"]),
        mask_ratio=float(data["mask_ratio"]),
        block_length=int(data["block_length"]),
        mask_channel=int(data["channel"]),
        resource_coefficient=float(contract["resource"]["coefficient"]),
        resource_weights=profile.weights_uj,
        resource_normalization_reference_uj=profile.normalization_reference_uj,
        action_q_hidden_dim=int(item["action_q_hidden_dim"]),
        action_q_coefficient=float(item["action_q_coefficient"]),
        quadrature_points=int(item["quadrature_points"]),
    )


def _validate_paired_gate_parent(contract: dict) -> dict:
    expected = contract["paired_gate_parent"]
    path = Path(expected["result"])
    if sha256_file(path) != expected["outer_sha256"]:
        raise ValueError("paired gate result outer SHA-256 differs from contract")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("contract_sha256") != expected["contract_sha256"]:
        raise ValueError("paired gate contract SHA-256 differs from counterfactual parent")
    if payload.get("result_sha256") != expected["result_sha256"]:
        raise ValueError("paired gate result SHA-256 differs from counterfactual parent")
    if payload.get("result", {}).get("decision") != expected["required_decision"]:
        raise ValueError("paired gate parent did not admit counterfactual-Q implementation")
    if payload.get("held_out_test_consulted") is not False:
        raise ValueError("paired gate parent consulted the test split")
    return {
        "path": str(path),
        "outer_sha256": expected["outer_sha256"],
        "result_sha256": expected["result_sha256"],
        "decision": expected["required_decision"],
    }


def _decision(result: dict, contract: dict, math_checks: dict) -> dict:
    acceptance = contract["acceptance"]
    evaluations = result["evaluations"]
    expected_fields = [
        "sensor",
        "sensor_mask",
        "hidden",
        "mailbox_message",
        "mailbox_metadata",
    ]
    if result.get("actor_observation_fields") != expected_fields:
        raise ValueError("counterfactual actor violated the frozen local-only contract")
    if result.get("held_out_test_consulted") is not False:
        raise ValueError("counterfactual result consulted the held-out test")
    if any(
        report.get("split") != "val" or report.get("held_out_test_consulted") is not False
        for report in evaluations.values()
    ):
        raise ValueError("counterfactual evaluation escaped the validation-only contract")
    schedule_hashes = {report.get("schedule_sha256") for report in evaluations.values()}
    if len(schedule_hashes) != 1 or None in schedule_hashes:
        raise ValueError("counterfactual evaluation schedules differ across interventions")
    if not math_checks.get("permutation_pass") or not math_checks.get("quadrature_pass"):
        raise ValueError("counterfactual action-Q runtime math contract failed")
    initial = result["evaluations"]["initial_policy"]
    final = result["evaluations"]["final_policy"]
    all_on = result["evaluations"]["all_on"]
    tolerance = float(acceptance["strict_tolerance"])
    rmse_pass = final["rmse"] <= float(acceptance["warm_start_validation_rmse_max"])
    energy_pass = final["normalized_realized_energy"] <= float(
        acceptance["warm_start_normalized_energy_max"]
    )
    strict = (
        final["rmse"] < initial["rmse"] - tolerance
        or final["normalized_realized_energy"]
        < initial["normalized_realized_energy"] - tolerance
    )
    all_on_pass = final["rmse"] <= all_on["rmse"] * (
        1.0 + float(acceptance["all_on_rmse_noninferiority_margin"])
    )
    passed = bool(rmse_pass and energy_pass and strict and all_on_pass)
    return {
        "passed": passed,
        "disposition": (
            "run_action_q_intervention_alignment_before_seed_expansion"
            if passed
            else "stop_counterfactual_q_v1"
        ),
        "warm_rmse_pass": bool(rmse_pass),
        "warm_energy_pass": bool(energy_pass),
        "strict_improvement": bool(strict),
        "all_on_noninferiority_pass": bool(all_on_pass),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("configs/experiments/uci_ps1_reconstruction_counterfactual_q_v1.yaml"),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _contract(args.contract)
        seed = int(contract["acceptance"]["seed"])
        parent = contract["parent"]
        checkpoint_path = Path(parent["checkpoint"])
        checkpoint_sha = sha256_file(checkpoint_path)
        if checkpoint_sha != parent["sha256"]:
            raise ValueError("checkpoint SHA-256 differs from frozen counterfactual contract")
        processed = Path(contract["data"]["processed"])
        data_sha = processed_fingerprint(processed)
        if data_sha != contract["data"]["processed_fingerprint"]:
            raise ValueError("processed fingerprint differs from frozen counterfactual contract")
        profile = load_energy_cost_profile(
            contract["resource"]["profile"],
            allow_provisional=bool(contract["resource"]["allow_provisional_energy"]),
        )
        if profile.sha256 != contract["resource"]["profile_sha256"]:
            raise ValueError("energy profile differs from frozen counterfactual contract")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg, state = validate_reconstruction_ctde_parent(
            checkpoint, processed_fingerprint=data_sha, seed=seed
        )
        algorithm = _algorithm(contract, profile)
        algorithm.validate()
        paired_gate_evidence = _validate_paired_gate_parent(contract)
        math_checks = validate_action_q_math_contract(
            cfg, quadrature_points=algorithm.quadrature_points
        )
        if not math_checks["permutation_pass"] or not math_checks["quadrature_pass"]:
            raise ValueError("counterfactual action-Q preflight math contract failed")
        plan = {
            "schema": "autorole.reconstruction-counterfactual-q-run",
            "schema_version": 1,
            "dry_run": bool(args.dry_run),
            "paper_eligible": False,
            "held_out_test_consulted": False,
            "contract": str(args.contract),
            "contract_sha256": contract_sha,
            "processed_fingerprint": data_sha,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
            "seed": seed,
            "energy_profile": profile.as_dict(),
            "paired_gate_evidence": paired_gate_evidence,
            "action_q_math_contract": math_checks,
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
        result = train_reconstruction_counterfactual(
            load_sensor_graph(processed), cfg, state, algorithm, seed=seed, device=args.device
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        actor_path = args.out.with_suffix(".actor.pt")
        torch.save(
            {
                "schema": "autorole.reconstruction-counterfactual-q-actor",
                "schema_version": 1,
                "parent_checkpoint_sha256": checkpoint_sha,
                "contract_sha256": contract_sha,
                "seed": seed,
                "actor_state": {
                    name: value.detach().cpu()
                    for name, value in result["policy"].state_dict().items()
                    if not name.startswith("cell.")
                },
            },
            actor_path,
        )
        compact = {
            key: value
            for key, value in result.items()
            if key not in {"policy", "value_critic", "action_q"}
        }
        output = {
            **plan,
            "dry_run": False,
            "actor_artifact": str(actor_path),
            "actor_sha256": sha256_file(actor_path),
            "decision": _decision(result, contract, math_checks),
            "result": compact,
        }
        args.out.write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps({"out": str(args.out), "decision": output["decision"]}, sort_keys=True))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
