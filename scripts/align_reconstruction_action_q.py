#!/usr/bin/env python3
"""Replay seed-7 once and align its action-Q ranking to exact paired interventions."""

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
from autorole.train.reconstruction_action_q_alignment import (
    ActionQAlignmentConfig,
    run_action_q_intervention_alignment,
)
from autorole.train.reconstruction_counterfactual import train_reconstruction_counterfactual
from autorole.train.reconstruction_ctde_contract import validate_reconstruction_ctde_parent
from autorole.train.replay_policy import trainable_parameter_fingerprint
from scripts.train_reconstruction_counterfactual import (
    _algorithm,
    _contract as counterfactual_contract,
    _validate_paired_gate_parent,
)


def _contract(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if (
        contract.get("schema")
        != "autorole.reconstruction-action-q-alignment-experiment"
        or contract.get("schema_version") != 1
    ):
        raise ValueError("unsupported action-Q alignment contract")
    if contract.get("classification") != "exploratory_mechanism_calibration":
        raise ValueError("action-Q alignment must remain exploratory")
    if contract.get("interventions", {}).get("held_out_test_consulted") is not False:
        raise ValueError("action-Q alignment must prohibit test consultation")
    intervention = contract["interventions"]
    expected = {
        "split": "val",
        "hold_other_coordinates": "deterministic_gate_mean",
        "prediction_reference": "persistent_low_arm_state",
        "prediction_aggregation": "gamma_weighted_mean_same_state_q_high_minus_q_low",
    }
    if any(intervention.get(name) != value for name, value in expected.items()):
        raise ValueError("action-Q alignment implementation contract differs")
    if int(intervention["intervention_duration_steps"]) != int(intervention["horizon"]):
        raise ValueError("action-Q intervention duration must equal the horizon")
    return contract, hashlib.sha256(payload).hexdigest()


def _alignment_config(contract: dict) -> ActionQAlignmentConfig:
    item = contract["interventions"]
    gate = contract["acceptance"]
    return ActionQAlignmentConfig(
        horizon=int(item["horizon"]),
        episodes=int(item["episodes"]),
        episode_seed_offset=int(item["episode_seed_offset"]),
        low_gate=float(item["low_gate"]),
        high_gate=float(item["high_gate"]),
        gamma=float(item["discounted_return_gamma"]),
        minimum_usable_pairs=int(gate["minimum_usable_pairs"]),
        actual_delta_epsilon=float(gate["actual_delta_epsilon"]),
        predicted_delta_epsilon=float(gate["predicted_delta_epsilon"]),
        minimum_sample_sign_agreement=float(gate["minimum_sample_sign_agreement"]),
        minimum_spearman_rank=float(gate["minimum_spearman_rank"]),
        minimum_coordinate_median_sign_agreement=float(
            gate["minimum_coordinate_median_sign_agreement"]
        ),
    )


def _load_prior(contract: dict) -> tuple[dict, dict]:
    parent = contract["counterfactual_parent"]
    counterfactual_path = Path(parent["contract"])
    counterfactual, contract_sha = counterfactual_contract(counterfactual_path)
    if contract_sha != parent["contract_sha256"]:
        raise ValueError("counterfactual parent contract SHA-256 differs")
    result_path = Path(parent["result"])
    if sha256_file(result_path) != parent["outer_sha256"]:
        raise ValueError("counterfactual parent result SHA-256 differs")
    prior = json.loads(result_path.read_text(encoding="utf-8"))
    if prior.get("contract_sha256") != contract_sha:
        raise ValueError("counterfactual result/contract lineage differs")
    if prior.get("actor_sha256") != parent["actor_sha256"]:
        raise ValueError("counterfactual actor SHA-256 differs")
    if prior.get("decision", {}).get("disposition") != parent["required_decision"]:
        raise ValueError("counterfactual parent did not admit action-Q alignment")
    environment_path = (
        Path(".researchops/state/runs") / parent["immutable_run_id"] / "environment.json"
    )
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    if environment.get("git", {}).get("commit") != parent["training_commit"]:
        raise ValueError("counterfactual immutable run commit differs")
    for source, expected_sha in parent["training_source_sha256"].items():
        if sha256_file(source) != expected_sha:
            raise ValueError(f"counterfactual training source changed: {source}")
    return counterfactual, prior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(
            "configs/experiments/uci_ps1_reconstruction_action_q_alignment_v1.yaml"
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        contract, contract_sha = _contract(args.contract)
        counterfactual, prior = _load_prior(contract)
        seed = int(counterfactual["acceptance"]["seed"])
        processed = Path(counterfactual["data"]["processed"])
        data_sha = processed_fingerprint(processed)
        if data_sha != counterfactual["data"]["processed_fingerprint"]:
            raise ValueError("alignment processed fingerprint differs")
        profile = load_energy_cost_profile(
            counterfactual["resource"]["profile"],
            allow_provisional=bool(counterfactual["resource"]["allow_provisional_energy"]),
        )
        if profile.sha256 != counterfactual["resource"]["profile_sha256"]:
            raise ValueError("alignment energy profile differs")
        parent = counterfactual["parent"]
        checkpoint_path = Path(parent["checkpoint"])
        if sha256_file(checkpoint_path) != parent["sha256"]:
            raise ValueError("alignment checkpoint SHA-256 differs")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg, state = validate_reconstruction_ctde_parent(
            checkpoint, processed_fingerprint=data_sha, seed=seed
        )
        algorithm = _algorithm(counterfactual, profile)
        alignment = _alignment_config(contract)
        paired_gate = _validate_paired_gate_parent(counterfactual)
        paired_payload = json.loads(Path(paired_gate["path"]).read_text(encoding="utf-8"))
        allowed = set(contract["interventions"]["allowed_gates"])
        coordinates = [
            row
            for row in paired_payload["result"]["passing_coordinates"]
            if row["gate_name"] in allowed
        ]
        coordinate_keys = [
            (int(row["node_index"]), str(row["gate_name"])) for row in coordinates
        ]
        required_count = int(contract["interventions"]["required_coordinate_count"])
        if len(coordinate_keys) != required_count or len(set(coordinate_keys)) != required_count:
            raise ValueError("action-Q alignment coordinates are missing or duplicated")
        if any(gate_name not in {"communication", "message"} for _, gate_name in coordinate_keys):
            raise ValueError("action-Q alignment contains an unsupported gate")
        plan = {
            "schema": "autorole.reconstruction-action-q-alignment-run",
            "schema_version": 1,
            "dry_run": bool(args.dry_run),
            "paper_eligible": False,
            "held_out_test_consulted": False,
            "contract": str(args.contract),
            "contract_sha256": contract_sha,
            "counterfactual_contract_sha256": contract["counterfactual_parent"][
                "contract_sha256"
            ],
            "counterfactual_result_sha256": contract["counterfactual_parent"][
                "outer_sha256"
            ],
            "seed": seed,
            "coordinate_count": len(coordinates),
            "alignment": alignment.__dict__,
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
        trained = train_reconstruction_counterfactual(
            load_sensor_graph(processed), cfg, state, algorithm, seed=seed, device=args.device
        )
        replay_actor_identical = (
            trained["final_actor_fingerprint"]
            == prior["result"]["final_actor_fingerprint"]
        )
        replay_evaluations_identical = (
            trained["evaluations"] == prior["result"]["evaluations"]
        )
        if not replay_actor_identical or not replay_evaluations_identical:
            raise ValueError("deterministic action-Q training replay differs from frozen parent")
        result = run_action_q_intervention_alignment(
            trained["policy"],
            trained["action_q"],
            load_sensor_graph(processed),
            cfg,
            algorithm,
            alignment,
            coordinates=coordinates,
            device=args.device,
        )
        output = {
            **plan,
            "dry_run": False,
            "deterministic_replay": {
                "actor_fingerprint_identical": replay_actor_identical,
                "evaluations_identical": replay_evaluations_identical,
                "temporary_action_q_retained": False,
                "replayed_action_q_fingerprint": trainable_parameter_fingerprint(
                    trained["action_q"]
                ),
            },
            "result": result,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {"out": str(args.out), "decision": result["decision"]}, sort_keys=True
            )
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
