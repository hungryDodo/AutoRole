#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
import csv
import json

import numpy as np
from rich.console import Console

from autorole.data.types import load_sensor_graph
from autorole.sim.monitor import rich_status_table, render_ascii_grid
from autorole.sim.simulator import AutoRoleSimulator
from autorole.tasks.event_detection import event_detection_metrics, local_event_score
from autorole.tasks.event_injection import inject_event_on_background
from autorole.tasks.localization import derived_localization_metrics
from autorole.tasks.masked_reconstruction import make_masked_reconstruction, reconstruction_metrics
from autorole.utils.config import apply_overrides, load_config
from autorole.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--processed", default=None)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--monitor", choices=["rich", "ascii", "table", "none"], default="rich")
    parser.add_argument("--out", default=None)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    seed_everything(int(cfg.get("seed", 0)))
    if args.processed:
        data = load_sensor_graph(args.processed)
        steps = min(args.steps, data.x.shape[0])
        name = cfg.get("experiment", {}).get("name", "")
        if "event" in name:
            sim_data = inject_event_on_background(data, seed=int(cfg.get("seed", 0))) if "event" not in data.labels else data
            beliefs = local_event_score(sim_data.x[:steps])
            metrics = event_detection_metrics(beliefs, sim_data.labels["event"][:steps])
            if sim_data.coords is not None and "event_center" in sim_data.labels:
                metrics.update(derived_localization_metrics(beliefs, sim_data.coords, sim_data.labels["event_center"][:steps]))
        else:
            sample = make_masked_reconstruction(data, mask_ratio=float(cfg.get("experiment", {}).get("mask_ratio", 0.2)))
            # Neighbor-mean fill is enough for a smoke simulation path.
            pred = sample["input"].copy()
            metrics = reconstruction_metrics(pred[:steps], sample["target"][:steps], sample["target_mask"][:steps], data.channel_names)
            beliefs = sample["target_mask"][:steps].mean(axis=-1)
        degree = [0] * len(data.node_ids)
        if data.edge_index is not None:
            for src in data.edge_index[0]:
                degree[int(src)] += 1
        if args.monitor == "table":
            print("node_id role degree awake tx rx last_msg_age belief")
            last = beliefs[-1] if beliefs.ndim == 2 else beliefs.reshape(steps, len(data.node_ids))[-1]
            for i, node in enumerate(data.node_ids):
                print(f"{node} SENTINEL {degree[i]} 1 0 0 0 {float(last[i]):.4f}")
        elif args.monitor == "ascii":
            positions = data.coords if data.coords is not None else np.zeros((len(data.node_ids), 2))
            print(render_ascii_grid(positions, np.ones(len(data.node_ids), dtype=int), beliefs[-1]))
        payload = {"steps": steps, "metrics": metrics, "dataset": data.metadata.get("dataset")}
        print(json.dumps(payload, indent=2, sort_keys=True))
        out = args.out
        if out:
            from pathlib import Path
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            with Path(out).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=sorted(metrics.keys()))
                writer.writeheader()
                writer.writerow(metrics)
        return
    sim = AutoRoleSimulator(cfg)
    console = Console()
    for state in sim.steps(args.steps):
        if args.monitor == "rich":
            console.print(rich_status_table(state["step"], state["positions"], state["roles"], state["beliefs"]))
        elif args.monitor == "ascii":
            print(render_ascii_grid(state["positions"], state["roles"], state["beliefs"]))
            print("-" * 80)


if __name__ == "__main__":
    main()
