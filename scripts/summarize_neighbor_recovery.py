#!/usr/bin/env python3
"""Summarize schedule-paired neighbor-recovery content evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.checkpoints import sha256_file
from autorole.train.neighbor_recovery import summarize_neighbor_recovery


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = {
        "baseline_report": str(args.baseline),
        "candidate_reports": [str(path) for path in args.report],
        "neighbor_probe": str(args.probe),
        "out": str(args.out),
        "split": "val",
    }
    if args.dry_run:
        print(json.dumps({**plan, "dry_run": True}, indent=2, sort_keys=True))
        return
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        probe = json.loads(args.probe.read_text(encoding="utf-8"))
        candidates = []
        report_hashes = {str(args.baseline): sha256_file(args.baseline)}
        for path in args.report:
            report = json.loads(path.read_text(encoding="utf-8"))
            checkpoint_path = Path(report["checkpoint"])
            if sha256_file(checkpoint_path) != report.get("checkpoint_sha256"):
                raise ValueError(f"checkpoint hash differs from report: {checkpoint_path}")
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            candidates.append((str(path), report, checkpoint))
            report_hashes[str(path)] = sha256_file(path)
        output = {
            **plan,
            "dry_run": False,
            "report_sha256": report_hashes,
            "probe_sha256": sha256_file(args.probe),
            **summarize_neighbor_recovery(
                (str(args.baseline), baseline), candidates, probe
            ),
        }
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(output, indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
