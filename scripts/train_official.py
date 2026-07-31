#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.official import STAGES, train_official_stage
from autorole.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one official/exploratory real-data stage.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--processed", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["fp32", "amp_fp16"], default=None)
    parser.add_argument("--run-kind", choices=["exploratory", "official"], default="exploratory")
    parser.add_argument("--paper-eligible", action="store_true")
    parser.add_argument(
        "--teacher-checkpoint",
        help="Required frozen teacher checkpoint for the student stage.",
    )
    parser.add_argument(
        "--init-checkpoint",
        help="Required student/AutoRole parent checkpoint for AutoRole or QAT.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.precision is not None:
        cfg.setdefault("training", {})["precision"] = args.precision
    rows = train_official_stage(
        args.stage,
        cfg,
        args.processed,
        args.out,
        task=args.task,
        method=args.method,
        seed=args.seed,
        epochs=args.epochs,
        max_steps=args.max_steps,
        device=args.device,
        run_kind=args.run_kind,
        paper_eligible=args.paper_eligible,
        teacher_checkpoint=args.teacher_checkpoint,
        init_checkpoint=args.init_checkpoint,
    )
    print(f"wrote {args.out} rows={len(rows)}")


if __name__ == "__main__":
    main()
