#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
from rich.console import Console
from rich.table import Table

from autorole.models.nas import filter_by_budget, search_space, select_candidates
from autorole.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-trials", type=int, default=12)
    parser.add_argument("--max-params", type=int, default=30000)
    parser.add_argument("--max-macs", type=int)
    parser.add_argument("--max-activation-bytes", type=int)
    parser.add_argument("--strategy", choices=["grid", "random", "largest_first"], default="random")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    candidates = select_candidates(
        filter_by_budget(
            search_space(),
            max_params=args.max_params,
            max_macs=args.max_macs,
            max_activation_bytes=args.max_activation_bytes,
        ),
        max_trials=args.max_trials,
        strategy=args.strategy,
        seed=cfg.get("seed", 0) if args.seed is None else args.seed,
    )
    table = Table(title="AutoRole resource-ladder candidates")
    for col in [
        "block",
        "depth",
        "heads",
        "hidden",
        "msg_bytes",
        "rounds",
        "reuse",
        "approx_params",
        "approx_macs",
        "approx_act_B",
    ]:
        table.add_column(col, justify="right")
    for c in candidates:
        table.add_row(
            c.block,
            str(c.depth),
            str(c.heads),
            str(c.hidden_dim),
            str(c.message_dim),
            str(c.communication_rounds),
            str(c.buffer_reuse),
            str(c.approx_params),
            str(c.approx_macs),
            str(c.approx_peak_activation_bytes),
        )
    Console().print(table)


if __name__ == "__main__":
    main()
