#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.graph.topology import is_connected, named_topology
from autorole.sim.network_backend import InMemoryNetworkBackend, NetworkFaultModel
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.utils.config import load_config


TOPOLOGIES = ("line", "star", "ring", "mesh", "random_connected")


def run_topology(args, kind: str) -> dict:
    cfg = load_config(args.config)
    cfg["data"]["num_nodes"] = args.nodes
    cfg["data"]["num_steps"] = max(args.steps, 1)
    cfg["graph"]["max_neighbors"] = max(args.nodes - 1, 1)
    physical = named_topology(args.nodes, "mesh", cfg["graph"]["max_neighbors"], args.seed)
    communication = named_topology(
        args.nodes, kind, cfg["graph"]["max_neighbors"], args.seed
    )
    trace: list[dict] = []

    def network_factory(topology, seed):
        return InMemoryNetworkBackend(
            topology,
            NetworkFaultModel(args.drop_probability, args.delay_steps),
            seed=seed,
            trace_sink=trace.append,
        )

    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=physical,
        communication_topology=communication,
        network_factory=network_factory,
    )
    env.reset(seed=args.seed)
    delivered_steps = 0
    for step in range(args.steps):
        if step == args.disconnect_step and args.nodes > 1:
            env.disconnect(args.disconnect_node)
        if step == args.recover_step and args.nodes > 1:
            env.recover(args.disconnect_node)
        actions = {
            agent: {
                "message": np.full(
                    cfg["model"]["message_dim"], index + step, dtype=np.float32
                ),
                "task": np.array([0.0], dtype=np.float32),
            }
            for index, agent in enumerate(env.possible_agents)
        }
        env.step(actions)
        delivered_steps += 1
    counts: dict[str, int] = {}
    for event in trace:
        counts[event["event"]] = counts.get(event["event"], 0) + 1
    return {
        "topology": kind,
        "nodes": args.nodes,
        "connected": is_connected(communication),
        "seed": args.seed,
        "steps": delivered_steps,
        "drop_probability": args.drop_probability,
        "delay_steps": args.delay_steps,
        "trace_counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dependency-light parallel swarm environment")
    parser.add_argument("--config", default="configs/continuous_role_smoke.yaml")
    parser.add_argument("--topology", choices=(*TOPOLOGIES, "all"), default="all")
    parser.add_argument("--nodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--drop-probability", type=float, default=0.1)
    parser.add_argument("--delay-steps", type=int, default=1)
    parser.add_argument("--disconnect-node", type=int, default=2)
    parser.add_argument("--disconnect-step", type=int, default=1)
    parser.add_argument("--recover-step", type=int, default=2)
    args = parser.parse_args()
    if args.nodes <= 0 or args.steps <= 0:
        parser.error("--nodes and --steps must be positive")
    if not 0 <= args.disconnect_node < args.nodes:
        parser.error("--disconnect-node must identify an existing node")

    kinds = TOPOLOGIES if args.topology == "all" else (args.topology,)
    for kind in kinds:
        print(json.dumps(run_topology(args, kind), sort_keys=True))


if __name__ == "__main__":
    main()
