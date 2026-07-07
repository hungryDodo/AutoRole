#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import argparse
from rich.console import Console
from rich.table import Table

from autorole.models.nas import filter_by_budget, search_space
from autorole.utils.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-trials", type=int, default=12)
    parser.add_argument("--max-params", type=int, default=30000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    candidates = filter_by_budget(search_space(), max_params=args.max_params)[: args.max_trials]
    table = Table(title="AutoRole resource-ladder candidates")
    for col in ["hidden", "msg_bytes", "neighbors", "rounds", "approx_params"]:
        table.add_column(col, justify="right")
    for c in candidates:
        table.add_row(str(c.hidden_dim), str(c.message_dim), str(c.max_neighbors), str(c.communication_rounds), str(c.approx_params))
    Console().print(table)


if __name__ == "__main__":
    main()
