#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.types import load_sensor_graph
from autorole.tasks.event_detection import event_detection_metrics, local_event_score
from autorole.tasks.event_injection import inject_event_on_background
from autorole.tasks.localization import derived_localization_metrics
from autorole.tasks.masked_reconstruction import make_masked_reconstruction, reconstruction_metrics
from autorole.utils.config import load_config


def infer_task(cfg: dict) -> str:
    name = cfg.get("experiment", {}).get("name", "")
    if "masked" in name or "reconstruction" in name:
        return "masked_reconstruction"
    if "localization" in name:
        return "localization"
    if "event" in name:
        return "event_detection"
    return cfg.get("task", "event_detection")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = load_sensor_graph(args.processed)
    task = infer_task(cfg)
    steps = min(args.steps, data.x.shape[0])
    metrics: dict
    if task == "masked_reconstruction":
        sample = make_masked_reconstruction(data, mask_ratio=float(cfg.get("experiment", {}).get("mask_ratio", 0.2)))
        metrics = reconstruction_metrics(sample["input"][:steps], sample["target"][:steps], sample["target_mask"][:steps], data.channel_names)
    elif task == "localization":
        injected = inject_event_on_background(data, seed=int(cfg.get("seed", 0)))
        score = local_event_score(injected.x[:steps])
        metrics = derived_localization_metrics(score, injected.coords, injected.labels["event_center"][:steps])
    else:
        labels = data.labels.get("event")
        if labels is None:
            injected = inject_event_on_background(data, seed=int(cfg.get("seed", 0)))
            labels = injected.labels["event"]
            score = local_event_score(injected.x[:steps])
        else:
            score = local_event_score(data.x[:steps])
        metrics = event_detection_metrics(score, labels[:steps])
    payload = {"task": task, "steps": steps, "metrics": metrics}
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
