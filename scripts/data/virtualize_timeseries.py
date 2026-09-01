#!/usr/bin/env python3
"""Create causal virtual-agent views from one node of a processed time series."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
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
        "--lag-strategy",
        choices=("independent", "graph_distance"),
        default="independent",
    )
    parser.add_argument("--lag-per-hop", type=int, default=1)
    parser.add_argument("--attenuation-per-hop", type=float, default=0.9)
    parser.add_argument(
        "--topology",
        choices=["line", "star", "ring", "mesh", "random_connected"],
        default="random_connected",
    )
    parser.add_argument("--max-neighbors", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--max-dense-bytes",
        type=int,
        default=512 * 1024 * 1024,
        help="Fail before materializing when dense x+mask alone exceed this many bytes.",
    )
    parser.add_argument("--allow-large-materialization", action="store_true")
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
            lag_strategy=args.lag_strategy,
            lag_per_hop=args.lag_per_hop,
            attenuation_per_hop=args.attenuation_per_hop,
            topology_kind=args.topology,
            max_neighbors=args.max_neighbors,
            seed=args.seed,
        )
        config.validate()
        if args.source_node < 0 or args.source_node >= len(source.node_ids):
            raise ValueError("source node is out of range")
        if args.max_dense_bytes <= 0:
            raise ValueError("max-dense-bytes must be positive")
        dense_elements = int(source.x.shape[0]) * args.nodes * int(source.x.shape[2])
        dense_x_mask_bytes = dense_elements * 2 * 4
        plan = {
            "claim_scope": "causal_virtual_views_not_physical_nodes_or_topology_fidelity",
            "processed": str(args.processed),
            "source_fingerprint": processed_fingerprint(args.processed),
            "source_shape": list(source.x.shape),
            "source_node_index": args.source_node,
            "source_node_id": source.node_ids[args.source_node],
            "config": asdict(config),
            "out": str(args.out),
            "estimated_dense_x_mask_bytes": dense_x_mask_bytes,
            "dense_materialization_limit_bytes": args.max_dense_bytes,
            "large_materialization_override_required": (
                dense_x_mask_bytes > args.max_dense_bytes
            ),
            "estimate_scope": "x_and_mask_only_actual_peak_and_output_can_be_larger",
        }
        if args.dry_run:
            print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
            return
        if dense_x_mask_bytes > args.max_dense_bytes and not args.allow_large_materialization:
            raise ValueError(
                "dense virtual x+mask estimate exceeds max-dense-bytes; use a bounded "
                "source artifact or explicitly pass --allow-large-materialization"
            )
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
