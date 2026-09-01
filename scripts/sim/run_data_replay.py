#!/usr/bin/env python3
"""Run a deterministic real ``SensorGraphData`` environment replay smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.sim.data_replay import SensorGraphReplayFactory
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.utils.config import load_config


def _adapt_config(cfg: dict, data, steps: int) -> dict:
    cfg["data"]["num_nodes"] = int(data.x.shape[1])
    cfg["data"]["num_steps"] = int(steps)
    cfg["model"]["sensor_dim"] = int(data.x.shape[2])
    max_degree = max(1, min(int(cfg["graph"]["max_neighbors"]), data.x.shape[1] - 1))
    cfg["graph"]["max_neighbors"] = max_degree
    cfg["hardware"]["max_mailbox_neighbors"] = max_degree
    return cfg


def _causal_actions(observations: dict[str, dict[str, np.ndarray]], message_dim: int) -> dict:
    """A deterministic local-only heuristic used only to exercise the environment."""

    actions = {}
    for agent, observation in observations.items():
        sensor = observation["sensor"]
        mask = observation["sensor_mask"]
        observed = sensor[mask > 0]
        prediction = float(observed.mean() > 0.0) if observed.size else 0.0
        message = np.zeros(message_dim, dtype=np.float32)
        width = min(message_dim, sensor.size)
        message[:width] = (sensor * mask).reshape(-1)[:width]
        actions[agent] = {
            "message": message,
            "task": np.asarray([prediction], dtype=np.float32),
            "role_action": np.ones(5, dtype=np.float32),
        }
    return actions


def _batch_summary(batch) -> dict:
    source_indices = [int(index) for index in batch.source_indices]
    digest = hashlib.sha256(np.asarray(source_indices, dtype=np.int64).tobytes()).hexdigest()
    return {
        **batch.replay_info,
        "source_indices_sha256": digest,
        "source_indices": source_indices,
        "coordinate_provenance": batch.coordinate_provenance,
        "event_positive_count": int(np.count_nonzero(batch.event_region > 0)),
    }


def run(args: argparse.Namespace) -> dict:
    data = load_sensor_graph(args.processed, normalize=args.normalize)
    cfg = _adapt_config(load_config(args.config), data, args.steps)
    factory = SensorGraphReplayFactory(
        data,
        split=args.split,
        label_name=args.label,
        episode_steps=args.steps,
        selection_seed=args.selection_seed,
        coordinate_seed=args.coordinate_seed,
        gap_factor=args.gap_factor,
    )
    episodes = []
    if args.dry_run:
        for episode in range(args.episodes):
            batch = factory(cfg, args.seed + episode)
            episodes.append(_batch_summary(batch))
    else:
        env = AutoRoleParallelEnv(cfg, batch_factory=factory)
        for episode in range(args.episodes):
            observations, reset_infos = env.reset(seed=args.seed + episode)
            batch = env.batch
            reward_sum = 0.0
            executed_steps = 0
            target_positive_count = 0
            while observations:
                actions = _causal_actions(observations, int(cfg["model"]["message_dim"]))
                observations, rewards, _, truncations, infos = env.step(actions)
                reward_sum += float(sum(rewards.values()))
                target_positive_count += sum(info["target"] > 0 for info in infos.values())
                executed_steps += 1
                if all(truncations.values()):
                    break
            episode_summary = _batch_summary(batch)
            episode_summary.update(
                {
                    "executed_steps": executed_steps,
                    "team_reward_sum": reward_sum,
                    "reward_target_positive_count": int(target_positive_count),
                    "reset_coordinate_provenance": reset_infos["node_0"][
                        "coordinate_provenance"
                    ],
                }
            )
            episodes.append(episode_summary)
    return {
        "claim_scope": "environment_plumbing_smoke_not_marl_or_model_quality",
        "dry_run": bool(args.dry_run),
        "normalized": bool(args.normalize),
        "seed": int(args.seed),
        "factory": factory.describe(),
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay processed real sensor data through the causal parallel environment"
    )
    parser.add_argument("--processed", required=True, help="processed SensorGraphData directory")
    parser.add_argument("--config", default="configs/continuous_role_smoke.yaml")
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    parser.add_argument("--label", default="event")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--coordinate-seed", type=int, default=23)
    parser.add_argument("--gap-factor", type=float, default=1.5)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or args.episodes <= 0:
        parser.error("--steps and --episodes must be positive")
    try:
        payload = run(args)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
