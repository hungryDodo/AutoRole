#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse

from rich.console import Console

from autorole.sim.monitor import rich_status_table, render_ascii_grid
from autorole.sim.simulator import AutoRoleSimulator
from autorole.utils.config import apply_overrides, load_config
from autorole.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--monitor", choices=["rich", "ascii", "none"], default="rich")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    seed_everything(int(cfg.get("seed", 0)))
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
