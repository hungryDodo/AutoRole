#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.indoor_fire import load_indoor_fire_dataset
from autorole.data.intel import load_intel_dataset
from autorole.data.lwsndr import load_lwsndr_dataset
from autorole.data.types import save_sensor_graph
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["intel", "lwsndr", "indoor_fire"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else {}
    if args.dataset == "intel":
        graph_cfg = cfg.get("graph", {})
        data = load_intel_dataset(args.data_root, args.max_rows, args.max_steps, args.max_nodes, graph_cfg)
    elif args.dataset == "lwsndr":
        subset = cfg.get("data", {}).get("subset", "multihop")
        data = load_lwsndr_dataset(args.data_root, subset=subset)
    else:
        data = load_indoor_fire_dataset(args.data_root, args.max_rows, args.max_steps, args.max_nodes)
    save_sensor_graph(data, args.out)
    print(f"wrote {args.out}: x={data.x.shape} labels={list(data.labels)} edges={0 if data.edge_index is None else data.edge_index.shape[1]}")


if __name__ == "__main__":
    main()
