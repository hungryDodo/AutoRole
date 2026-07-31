#!/usr/bin/env python3
"""Summarize an existing board-farm JSONL log without touching hardware."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.profile_summary import summarize_profile_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize offline board-farm JSONL telemetry")
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--output", type=Path, help="optional derived JSON output")
    args = parser.parse_args()
    try:
        summary = summarize_profile_jsonl(args.jsonl)
        text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
