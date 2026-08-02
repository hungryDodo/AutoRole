#!/usr/bin/env python3
"""Run paired exploratory gate-only PPO comparisons on real sensor replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean, pstdev
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.sim.data_replay import (
    BINARY_BALANCED_SAMPLING_POLICY,
    SAMPLING_POLICIES,
    SAMPLING_POLICY,
    SensorGraphReplayFactory,
)
from autorole.sim.role_transition import RoleUpdateConfig
from autorole.train.checkpoints import (
    processed_fingerprint,
    sha256_file,
    split_fingerprint,
)
from autorole.train.energy_cost import load_energy_cost_profile
from autorole.train.replay_experiment import load_replay_experiment_argv
from autorole.train.replay_evaluation import REPLAY_EVALUATION_PROTOCOL
from autorole.train.replay_ppo import ReplayPPOConfig, train_replay_ppo
from autorole.train.replay_topology import (
    REPLAY_TOPOLOGY_MODES,
    ReplayTopologySpec,
    has_explicit_real_topology,
)
from autorole.train.replay_topology import resolve_replay_topologies
from autorole.graph.regimes import topology_sha256


METHODS = {
    "ippo_direct": ("ippo", "direct"),
    "ippo_latent": ("ippo", "latent"),
    "rmappo_direct": ("rmappo", "direct"),
    "rmappo_latent": ("rmappo", "latent"),
}
WARM_START_STAGES = frozenset({"student", "multitask_pretrain"})


def _load_inputs(processed: Path, checkpoint: Path, device: str):
    data = load_sensor_graph(processed)
    if data.split is None:
        raise ValueError("processed replay data has no train/val/test split")
    data_id = processed_fingerprint(processed)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("stage") not in WARM_START_STAGES:
        raise ValueError(
            "replay PPO requires a float student or multitask_pretrain warm-start checkpoint"
        )
    if payload.get("data_fingerprint") != data_id:
        raise ValueError("checkpoint and processed data fingerprints differ")
    expected_split = split_fingerprint(data.split.train)
    if payload.get("split_id") != expected_split:
        raise ValueError("checkpoint and processed train split fingerprints differ")
    cfg = payload.get("cfg")
    if not isinstance(cfg, dict) or "model" not in payload:
        raise ValueError("checkpoint is missing cfg or model state")
    if cfg.get("roles", {}).get("mode") != "continuous":
        raise ValueError("student warm start must expose the continuous role interface")
    if cfg["model"].get("quantization", {}).get("mode", "float") != "float":
        raise ValueError("PPO warm start must be float; QAT follows policy selection")
    if int(cfg["data"]["num_nodes"]) != data.x.shape[1]:
        raise ValueError("checkpoint node count differs from replay data")
    if int(cfg["model"]["sensor_dim"]) != data.x.shape[2]:
        raise ValueError("checkpoint sensor dimension differs from replay data")
    return data, payload, cfg, data_id


def _variants(methods: list[str], latent_dims: list[int]) -> list[tuple[str, str, str, int]]:
    variants = []
    for method in methods:
        critic_mode, role_mode = METHODS[method]
        dimensions = latent_dims if role_mode == "latent" else [5]
        for latent_dim in dimensions:
            label = method if role_mode == "direct" else f"{method}_d{latent_dim}"
            variants.append((label, critic_mode, role_mode, latent_dim))
    return variants


def _resolve_sampling_policy(data, requested: str, evaluation_split: str) -> str:
    candidate = requested
    if candidate == "auto":
        candidate = data.metadata.get("recommended_replay_sampling_policy")
    if candidate is not None:
        candidate = str(candidate)
        if candidate not in SAMPLING_POLICIES:
            raise ValueError(
                "processed data recommends an unsupported replay sampling policy: "
                f"{candidate}"
            )
        return candidate
    try:
        for split in {"train", evaluation_split}:
            SensorGraphReplayFactory(
                data,
                split=split,
                sampling_policy=BINARY_BALANCED_SAMPLING_POLICY,
            )
    except ValueError:
        return SAMPLING_POLICY
    return BINARY_BALANCED_SAMPLING_POLICY


def _compact_evaluation(evaluation: dict) -> dict:
    return {
        key: value
        for key, value in evaluation.items()
        if key not in {"run_ids", "source_windows"}
    }


def _aggregate_runs(results: list[dict]) -> dict:
    groups: dict[tuple[str, float], list[dict]] = {}
    for result in results:
        groups.setdefault((result["method"], result["resource_coefficient"]), []).append(result)
    rows = []
    for (method, coefficient), runs in sorted(groups.items()):
        def summary(values) -> dict:
            values = [float(value) for value in values]
            return {"mean": fmean(values), "std": pstdev(values)}

        final = [run["final_evaluation"] for run in runs]
        initial = [run["initial_evaluation"] for run in runs]
        row = {
            "method": method,
            "resource_coefficient": coefficient,
            "seeds": [run["seed"] for run in runs],
            "mean_reward": summary(item["mean_reward"] for item in final),
            "reward_change": summary(
                end["mean_reward"] - start["mean_reward"]
                for start, end in zip(initial, final)
            ),
            "auprc": summary(item["auprc"] for item in final),
            "selective_auprc": summary(item["selective_auprc"] for item in final),
            "coverage_adjusted_auprc": summary(
                item["coverage_adjusted_auprc"] for item in final
            ),
            "task_active_rate": summary(item["task_active_rate"] for item in final),
            "resource_utilization": summary(
                item["mean_resource_utilization"] for item in final
            ),
            "realized_energy_uj": summary(
                item["mean_realized_energy_uj"] for item in final
            ),
            "mean_payload_elements": summary(
                item["mean_payload_elements"] for item in final
            ),
            "mean_attempted_hops": summary(
                item["mean_attempted_hops"] for item in final
            ),
            "mean_attempted_hop_payload_elements": summary(
                item["mean_attempted_hop_payload_elements"] for item in final
            ),
        }
        intervention_names = sorted(runs[0]["interventions"])
        if intervention_names:
            row["intervention_reward_change"] = {
                name: summary(
                    run["interventions"][name]["mean_reward"]
                    - run["final_evaluation"]["mean_reward"]
                    for run in runs
                )
                for name in intervention_names
            }
        rows.append(row)
    pareto = []
    for candidate in rows:
        quality = candidate["auprc"]["mean"]
        resource = candidate["resource_utilization"]["mean"]
        dominated = any(
            other["auprc"]["mean"] >= quality
            and other["resource_utilization"]["mean"] <= resource
            and (
                other["auprc"]["mean"] > quality
                or other["resource_utilization"]["mean"] < resource
            )
            for other in rows
        )
        if not dominated:
            pareto.append(
                {
                    "method": candidate["method"],
                    "resource_coefficient": candidate["resource_coefficient"],
                    "auprc_mean": quality,
                    "resource_utilization_mean": resource,
                }
            )
    return {"groups": rows, "exploratory_pareto": pareto}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare local-critic and centralized-critic PPO with direct gates or a "
            "continuous role encoder/decoder on paired real-data replay windows."
        )
    )
    parser.add_argument("--processed", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--experiment-config",
        type=Path,
        help="validated YAML defaults; later CLI arguments take precedence",
    )
    parser.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=list(METHODS))
    parser.add_argument("--latent-dims", nargs="+", type=int, default=[5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 13, 23])
    parser.add_argument("--resource-coefficients", nargs="+", type=float, default=[0.0, 0.05, 0.15])
    parser.add_argument("--energy-profile")
    parser.add_argument(
        "--allow-provisional-energy",
        action="store_true",
        help="permit a non-paper energy profile for explicitly exploratory training",
    )
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--parallel-envs", type=int, default=4)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--evaluation-episodes", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--topology", choices=["line", "star", "ring", "mesh", "random_connected"], default="ring")
    parser.add_argument("--topology-seed", type=int, default=23)
    parser.add_argument(
        "--topology-regime",
        choices=sorted(REPLAY_TOPOLOGY_MODES),
        default="static",
    )
    parser.add_argument(
        "--train-topology-families",
        nargs="+",
        default=["ring", "random_connected"],
    )
    parser.add_argument(
        "--held-out-topology-families",
        nargs="+",
        default=["line"],
    )
    parser.add_argument("--virtual-topology-probability", type=float, default=0.5)
    parser.add_argument("--extra-edge-probability", type=float, default=0.25)
    parser.add_argument("--selection-seed", type=int, default=7)
    parser.add_argument(
        "--sampling-policy",
        choices=["auto", *sorted(SAMPLING_POLICIES)],
        default="auto",
        help="auto uses processed-data provenance, otherwise selects an explicit replay policy",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluation-split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--role-update-mode",
        choices=["every_step", "periodic", "event", "hybrid"],
        default="every_step",
    )
    parser.add_argument("--role-update-interval", type=int, default=1)
    parser.add_argument("--role-min-hold", type=int, default=1)
    parser.add_argument("--role-max-hold", type=int, default=16)
    parser.add_argument("--role-sensor-threshold", type=float, default=0.25)
    parser.add_argument("--role-hidden-threshold", type=float, default=0.25)
    parser.add_argument("--role-update-penalty", type=float, default=0.0)
    parser.add_argument("--role-switch-penalty", type=float, default=0.0)
    parser.add_argument("--out", default="runs/fire_rl/_exploratory/replay_ppo.json")
    parser.add_argument("--policy-dir")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = _parser()
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--experiment-config", type=Path)
    selected, _ = bootstrap.parse_known_args()
    config_argv: list[str] = []
    experiment_config = None
    if selected.experiment_config is not None:
        try:
            config_argv, experiment_config = load_replay_experiment_argv(
                selected.experiment_config,
                valid_arguments={action.dest for action in parser._actions},
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
    args = parser.parse_args([*config_argv, *sys.argv[1:]])
    positive_counts = [args.horizon, args.parallel_envs, args.updates, args.ppo_epochs, args.evaluation_episodes]
    if min(positive_counts) <= 0 or min(args.latent_dims) <= 0:
        parser.error("horizon/env/update/epoch/evaluation and latent dimensions must be positive")
    if min(args.resource_coefficients) < 0:
        parser.error("resource coefficients must be non-negative")
    role_update = RoleUpdateConfig(
        mode=args.role_update_mode,
        interval=args.role_update_interval,
        min_hold=args.role_min_hold,
        max_hold=args.role_max_hold,
        sensor_threshold=args.role_sensor_threshold,
        hidden_threshold=args.role_hidden_threshold,
        update_penalty=args.role_update_penalty,
        switch_penalty=args.role_switch_penalty,
    )
    try:
        role_update.validate()
    except ValueError as error:
        parser.error(str(error))
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    processed = Path(args.processed)
    checkpoint = Path(args.checkpoint)
    data, payload, cfg, data_id = _load_inputs(processed, checkpoint, device)
    try:
        sampling_policy = _resolve_sampling_policy(
            data, args.sampling_policy, args.evaluation_split
        )
    except ValueError as error:
        parser.error(str(error))
    variants = _variants(args.methods, args.latent_dims)
    topology_spec = ReplayTopologySpec(
        mode=args.topology_regime,
        static_family=args.topology,
        topology_seed=args.topology_seed,
        train_families=tuple(args.train_topology_families),
        held_out_families=tuple(args.held_out_topology_families),
        virtual_probability=args.virtual_topology_probability,
        extra_edge_probability=args.extra_edge_probability,
    )
    try:
        topology_spec.validate()
        physical_topology, policy_regime = resolve_replay_topologies(data, cfg, topology_spec)
    except ValueError as error:
        parser.error(str(error))
    energy_profile = None
    resource_weights = ReplayPPOConfig().resource_weights
    if args.energy_profile:
        try:
            energy_profile = load_energy_cost_profile(
                args.energy_profile,
                allow_provisional=args.allow_provisional_energy,
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        resource_weights = energy_profile.weights_uj
    plan = {
        "dry_run": bool(args.dry_run),
        "run_kind": "exploratory",
        "paper_eligible": False,
        "claim_scope": "exploratory_gate_only_replay_ppo_not_canonical_rmappo_or_final_quality",
        "experiment_config": experiment_config,
        "processed": str(processed),
        "processed_fingerprint": data_id,
        "processed_topology_provenance": {
            "coordinate_provenance": data.metadata.get("coordinate_provenance"),
            "graph_provenance": data.metadata.get("graph_provenance"),
            "topology_claim": data.metadata.get("topology_claim"),
            "topology_evidence_class": data.metadata.get(
                "topology_evidence_class", "unspecified"
            ),
            "edge_count": (
                0 if data.edge_index is None else int(data.edge_index.shape[1])
            ),
            "real_topology_eligible": has_explicit_real_topology(data),
            "real_topology_eligible_semantics": (
                "dataset_nonvirtual_graph_not_necessarily_measured_radio"
            ),
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_stage": payload["stage"],
        "policy_topology": cfg.get("graph", {}).get("policy_topology", "dataset"),
        "replay_topology": args.topology,
        "replay_topology_spec": topology_spec.as_dict(),
        "physical_topology_hash": topology_sha256(physical_topology),
        "policy_topology_regime": (
            "static" if policy_regime is None else policy_regime.kind
        ),
        "message_content_policy": "frozen_supervised_warm_start",
        "task_content_policy": "frozen_supervised_warm_start",
        "optimized_action": "five_stochastic_resource_gates_only",
        "role_update": asdict(role_update),
        "role_update_likelihood_semantics": (
            "sampled gates and entropy enter PPO only when the local hold controller updates"
        ),
        "replay_sampling_policy": sampling_policy,
        "task_off_semantics": "fixed_abstention_penalty",
        "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
        "model_selection_metric": "system_auprc_inactive_task_output_zero",
        "device": device,
        "seeds": args.seeds,
        "training_budget": {
            "horizon": args.horizon,
            "parallel_envs": args.parallel_envs,
            "updates": args.updates,
            "ppo_epochs": args.ppo_epochs,
            "evaluation_episodes": args.evaluation_episodes,
            "evaluation_split": args.evaluation_split,
            "learning_rate": args.learning_rate,
            "selection_seed": args.selection_seed,
        },
        "resource_coefficients": args.resource_coefficients,
        "resource_cost_model": (
            energy_profile.as_dict()
            if energy_profile is not None
            else {
                "profile_id": "dimensionless_default_proxy",
                "paper_eligible": False,
                "weights": list(resource_weights),
            }
        ),
        "variants": [label for label, *_ in variants],
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return

    results = []
    total_runs = len(args.resource_coefficients) * len(args.seeds) * len(variants)
    paired_hashes: dict[tuple[int, float], tuple[str, str]] = {}
    paired_schedules: dict[str, dict] = {}
    for coefficient in args.resource_coefficients:
        for seed in args.seeds:
            for label, critic_mode, role_mode, latent_dim in variants:
                algorithm = ReplayPPOConfig(
                    critic_mode=critic_mode,
                    role_mode=role_mode,
                    role_latent_dim=latent_dim,
                    horizon=args.horizon,
                    parallel_envs=args.parallel_envs,
                    updates=args.updates,
                    ppo_epochs=args.ppo_epochs,
                    learning_rate=args.learning_rate,
                    resource_coefficient=coefficient,
                    resource_weights=resource_weights,
                    topology_kind=args.topology,
                    topology_seed=args.topology_seed,
                    selection_seed=args.selection_seed,
                    evaluation_episodes=args.evaluation_episodes,
                    sampling_policy=sampling_policy,
                    topology_regime=topology_spec.mode,
                    topology_train_families=topology_spec.train_families,
                    topology_held_out_families=topology_spec.held_out_families,
                    topology_virtual_probability=topology_spec.virtual_probability,
                    topology_extra_edge_probability=topology_spec.extra_edge_probability,
                    role_update=role_update,
                )
                result = train_replay_ppo(
                    data,
                    cfg,
                    payload["model"],
                    algorithm,
                    seed=seed,
                    device=device,
                    evaluation_split=args.evaluation_split,
                )
                manifest = result.pop("pairing_manifest")
                pair = (manifest["train"]["sha256"], manifest["evaluation"]["sha256"])
                key = (seed, float(coefficient))
                if key in paired_hashes and paired_hashes[key] != pair:
                    raise RuntimeError("comparison variants resolved different replay windows")
                paired_hashes[key] = pair
                schedule_key = f"seed_{seed}"
                if schedule_key in paired_schedules and (
                    paired_schedules[schedule_key]["train"]["sha256"],
                    paired_schedules[schedule_key]["evaluation"]["sha256"],
                ) != pair:
                    raise RuntimeError("resource coefficients resolved different replay windows")
                paired_schedules.setdefault(schedule_key, manifest)
                policy = result.pop("policy")
                result.pop("critic")
                result["initial_evaluation"] = _compact_evaluation(result["initial_evaluation"])
                result["final_evaluation"] = _compact_evaluation(result["final_evaluation"])
                result["interventions"] = {
                    name: _compact_evaluation(evaluation)
                    for name, evaluation in result["interventions"].items()
                }
                result.update(
                    method=label,
                    resource_coefficient=float(coefficient),
                    pairing_manifest_sha256={
                        "train": pair[0],
                        "evaluation": pair[1],
                    },
                )
                results.append(result)
                print(
                    json.dumps(
                        {
                            "event": "replay_ppo_run_complete",
                            "completed": len(results),
                            "total": total_runs,
                            "method": label,
                            "seed": seed,
                            "resource_coefficient": float(coefficient),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                if args.policy_dir:
                    destination = Path(args.policy_dir) / f"{label}.cost_{coefficient:g}.seed_{seed}.pt"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "kind": "exploratory_gate_only_replay_policy",
                            "paper_eligible": False,
                            "method": label,
                            "seed": seed,
                            "resource_coefficient": coefficient,
                            "resource_cost_model": plan["resource_cost_model"],
                            "algorithm": asdict(algorithm),
                            "source_checkpoint_sha256": plan["checkpoint_sha256"],
                            "data_fingerprint": data_id,
                            "replay_evaluation_protocol": REPLAY_EVALUATION_PROTOCOL,
                            "model": policy.state_dict(),
                        },
                        destination,
                    )
    output = {
        **plan,
        "dry_run": False,
        "paper_eligible": False,
        "paired_schedules": paired_schedules,
        "aggregate": _aggregate_runs(results),
        "runs": results,
    }
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(rendered, encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(destination),
                "runs": len(results),
                "claim_scope": plan["claim_scope"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
