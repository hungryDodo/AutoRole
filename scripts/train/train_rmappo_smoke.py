#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.rmappo import RMAPPOConfig, train_coordination_smoke
from autorole.train.energy_cost import load_energy_cost_profile
from autorole.utils.config import load_config


def _model_config(path: str, nodes: int, hidden_dim: int) -> dict:
    cfg = load_config(path)
    cfg.setdefault("roles", {})["mode"] = "continuous"
    cfg.setdefault("data", {})["num_nodes"] = nodes
    cfg.setdefault("model", {}).update(
        {
            "sensor_dim": 1,
            "hidden_dim": hidden_dim,
            "message_dim": 4,
            "task_dim": 1,
            "sensor_embed_dim": hidden_dim,
            "msg_embed_dim": hidden_dim,
            "role_count": 5,
            "role_latent_dim": 5,
        }
    )
    cfg.setdefault("graph", {})["max_neighbors"] = max(nodes - 1, 1)
    cfg.setdefault("hardware", {})["max_mailbox_neighbors"] = max(nodes - 1, 1)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a minimal recurrent MAPPO continuous-role coordination smoke."
    )
    parser.add_argument("--config", default="configs/continuous_role_smoke.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--parallel-envs", type=int, default=48)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--observation-noise", type=float, default=0.2)
    parser.add_argument("--beta-concentration", type=float, default=8.0)
    parser.add_argument("--energy-profile", type=Path)
    parser.add_argument("--energy-penalty-coefficient", type=float, default=0.0)
    parser.add_argument("--allow-provisional-energy", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", help="Optional JSON result path.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.nodes < 2 or args.updates <= 0 or args.horizon <= 0:
        parser.error("--nodes must be >=2 and update/horizon counts must be positive")
    if args.energy_penalty_coefficient < 0:
        parser.error("--energy-penalty-coefficient must be non-negative")
    if args.energy_penalty_coefficient > 0 and args.energy_profile is None:
        parser.error("a positive energy penalty requires --energy-profile")
    try:
        energy_profile = (
            None
            if args.energy_profile is None
            else load_energy_cost_profile(
                args.energy_profile,
                allow_provisional=args.allow_provisional_energy,
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu"
        if args.device == "auto"
        else args.device
    )
    model_cfg = _model_config(args.config, args.nodes, args.hidden_dim)
    algorithm = RMAPPOConfig(
        updates=args.updates,
        horizon=args.horizon,
        parallel_envs=args.parallel_envs,
        ppo_epochs=args.ppo_epochs,
        learning_rate=args.learning_rate,
        entropy_coefficient=0.0,
        observation_noise=args.observation_noise,
        beta_concentration=args.beta_concentration,
        energy_penalty_coefficient=args.energy_penalty_coefficient,
        energy_weights=(
            None if energy_profile is None else energy_profile.weights_uj
        ),
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "device": device,
                    "seeds": args.seeds,
                    "nodes": args.nodes,
                    "algorithm": algorithm.__dict__,
                    "energy_profile": (
                        None if energy_profile is None else energy_profile.as_dict()
                    ),
                },
                sort_keys=True,
            )
        )
        return

    runs = []
    for seed in args.seeds:
        result = train_coordination_smoke(
            model_cfg, algorithm, seed=seed, device=device
        )
        runs.append(
            {
                key: value
                for key, value in result.items()
                if key not in {"policy", "critic", "history"}
            }
            | {"last_update": result["history"][-1]}
        )
    payload = {
        "kind": "algorithm_smoke_not_task_result",
        "device": device,
        "energy_profile": (
            None if energy_profile is None else energy_profile.as_dict()
        ),
        "runs": runs,
        "mean_initial_return": sum(run["initial_return"] for run in runs) / len(runs),
        "mean_final_return": sum(run["final_return"] for run in runs) / len(runs),
        "all_above_fixed_half": all(
            run["final_return"] > run["fixed_half_return"] for run in runs
        ),
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered)
    if args.out:
        destination = Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
