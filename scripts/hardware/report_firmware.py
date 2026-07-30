#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autorole.hardware.firmware_report import analyze_firmware


def main() -> None:
    parser = argparse.ArgumentParser(description="Report Zephyr ELF sections, SRAM objects, and stack frames")
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze_firmware(args.build_dir)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
