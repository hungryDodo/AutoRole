#!/usr/bin/env python3
"""Create causal virtual-agent views from one node of a processed time series."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph, save_sensor_graph
from autorole.data.virtual_views import CausalVirtualViewConfig, virtualize_sensor_node
from autorole.train.checkpoints import processed_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--source-node", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--max-lag", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--gain-min", type=float, default=0.8)
    parser.add_argument("--gain-max", type=float, default=1.2)
    parser.add_argument(
        "--topology",
        choices=["line", "star", "ring", "mesh", "random_connected"],
        default="random_connected",
    )
    parser.add_argument("--max-neighbors", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        source = load_sensor_graph(args.processed, normalize=False)
        config = CausalVirtualViewConfig(
            num_nodes=args.nodes,
            max_lag=args.max_lag,
            noise_std=args.noise_std,
            gain_min=args.gain_min,
            gain_max=args.gain_max,
            topology_kind=args.topology,
            max_neighbors=args.max_neighbors,
            seed=args.seed,
        )
        config.validate()
        if args.source_node < 0 or args.source_node >= len(source.node_ids):
            raise ValueError("source node is out of range")
        plan = {
            "claim_scope": "causal_virtual_views_not_physical_nodes_or_topology_fidelity",
            "processed": str(args.processed),
            "source_fingerprint": processed_fingerprint(args.processed),
            "source_shape": list(source.x.shape),
            "source_node_index": args.source_node,
            "source_node_id": source.node_ids[args.source_node],
            "config": asdict(config),
            "out": str(args.out),
        }
        if args.dry_run:
            print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
            return
        virtual = virtualize_sensor_node(
            source,
            args.source_node,
            config,
            source_fingerprint=plan["source_fingerprint"],
        )
        save_sensor_graph(virtual, args.out)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                **plan,
                "dry_run": False,
                "shape": list(virtual.x.shape),
                "valid_fraction": float(virtual.mask.mean()),
                "output_fingerprint": processed_fingerprint(args.out),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
