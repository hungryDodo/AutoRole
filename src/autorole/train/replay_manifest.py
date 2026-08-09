"""Deterministic source-window manifests for paired replay comparisons."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Sequence

from autorole.data.types import SensorGraphData
from autorole.models.role_decoder import ACTION_NAMES
from autorole.sim.data_replay import SAMPLING_POLICY
from autorole.sim.replay_faults import SignalHoldoutSpec
from autorole.train.energy_cost import EVENT_NAMES
from autorole.train.replay_evaluation import RealizedResourceCost, make_replay_env
from autorole.train.replay_topology import ReplayTopologySpec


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
    resource_event_weights: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0),
    resource_normalization_reference_uj: float | None = None,
    sampling_policy: str = SAMPLING_POLICY,
    topology_spec: ReplayTopologySpec | None = None,
    signal_holdout: SignalHoldoutSpec | None = None,
) -> dict:
    """Resolve every paired window before training and hash its full provenance."""

    cost = RealizedResourceCost(
        resource_coefficient,
        int(cfg["model"]["message_dim"]),
        resource_weights,
        event_weights=resource_event_weights,
        normalization_reference_uj=resource_normalization_reference_uj,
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
        topology_spec=topology_spec,
        signal_holdout=signal_holdout,
    )
    records = []
    for episode_seed in seeds:
        _, infos = env.reset(seed=int(episode_seed))
        assert env.batch is not None and env.communication_topology is not None
        first = infos[env.possible_agents[0]]
        record = {
            "seed": int(episode_seed),
            "run_id": first.get("run_id"),
            "source_indices": env.batch.source_indices.astype(int).tolist(),
            "physical_topology_hash": first["physical_topology_hash"],
            "policy_topology_hash": first["policy_topology_hash"],
            "physical_topology_manifest": first["physical_topology_manifest"],
            "policy_topology_manifest": first["policy_topology_manifest"],
        }
        if signal_holdout is not None:
            record["signal_holdout"] = first["signal_holdout"]
        records.append(record)
    canonical = {
        "split": split,
        "sampling_policy": sampling_policy,
        "selection_seed": int(selection_seed),
        "topology_kind": topology_kind,
        "topology_seed": int(topology_seed),
        "topology_spec": None if topology_spec is None else topology_spec.as_dict(),
        "fault_model": (
            "in_memory_default_no_fault"
            if signal_holdout is None
            else {"signal_holdout": signal_holdout.as_dict()}
        ),
        "episodes": records,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return {
        **canonical,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "resource_cost": {
            "coefficient": float(resource_coefficient),
            "action_names": list(ACTION_NAMES),
            "weights": [float(value) for value in resource_weights],
            "event_names": list(EVENT_NAMES),
            "event_weights": [float(value) for value in resource_event_weights],
            "normalization_reference_uj": cost.normalization_reference_uj,
        },
    }


__all__ = ["build_replay_schedule_manifest"]
