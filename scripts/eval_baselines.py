#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.baselines import evaluate_baselines
from autorole.data.types import load_sensor_graph
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--max-batches", type=int, default=2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    task = "event_detection" if "event" in cfg.get("experiment", {}).get("name", "") else "masked_reconstruction"
    data = load_sensor_graph(args.processed)
    result = evaluate_baselines(data, task=task, max_batches=args.max_batches)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
