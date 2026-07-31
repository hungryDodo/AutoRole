"""Deterministic source-window manifests for paired replay comparisons."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Sequence

from autorole.data.types import SensorGraphData
from autorole.sim.data_replay import SAMPLING_POLICY
from autorole.train.replay_evaluation import RealizedResourceCost, make_replay_env


def build_replay_schedule_manifest(
    data: SensorGraphData,
    cfg: Dict,
    *,
    split: str,
    seeds: Sequence[int],
    horizon: int,
    selection_seed: int,
    topology_kind: str,
    topology_seed: int,
    resource_coefficient: float,
    resource_weights: Sequence[float],
    sampling_policy: str = SAMPLING_POLICY,
) -> dict:
    """Resolve every paired window before training and hash its full provenance."""

    cost = RealizedResourceCost(
        resource_coefficient,
        int(cfg["model"]["message_dim"]),
        resource_weights,
    )
    env = make_replay_env(
        data,
        cfg,
        split=split,
        horizon=horizon,
        selection_seed=selection_seed,
        topology_kind=topology_kind,
        topology_seed=topology_seed,
        cost_model=cost,
        sampling_policy=sampling_policy,
    )
    records = []
    for episode_seed in seeds:
        _, infos = env.reset(seed=int(episode_seed))
        assert env.batch is not None and env.communication_topology is not None
        first = infos[env.possible_agents[0]]
        records.append(
            {
                "seed": int(episode_seed),
                "run_id": first.get("run_id"),
                "source_indices": env.batch.source_indices.astype(int).tolist(),
            }
        )
    canonical = {
        "split": split,
        "sampling_policy": sampling_policy,
        "selection_seed": int(selection_seed),
        "topology_kind": topology_kind,
        "topology_seed": int(topology_seed),
        "topology_neighbors": env.communication_topology.neighbors.astype(int).tolist(),
        "fault_model": "in_memory_default_no_fault",
        "episodes": records,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return {**canonical, "sha256": hashlib.sha256(encoded).hexdigest()}


__all__ = ["build_replay_schedule_manifest"]
