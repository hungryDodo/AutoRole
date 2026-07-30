#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.quantization_recovery import run_quantization_recovery
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure float -> PTQ-Q7 -> QAT-Q7 -> exported-int8 accuracy on matched data"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--float-epochs", type=int, default=20)
    parser.add_argument("--qat-epochs", type=int, default=20)
    parser.add_argument("--qat-learning-rate", type=float, default=3e-4)
    parser.add_argument("--qat-distill-weight", type=float, default=0.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_quantization_recovery(
        load_config(args.config),
        float_epochs=args.float_epochs,
        qat_epochs=args.qat_epochs,
        device=args.device,
        qat_learning_rate=args.qat_learning_rate,
        qat_distill_weight=args.qat_distill_weight,
    )
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
