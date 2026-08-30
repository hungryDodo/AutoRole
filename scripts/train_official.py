#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.train.official import STAGES, train_official_stage
from autorole.train.checkpoint_selection import CHECKPOINT_SELECTIONS
from autorole.utils.config import apply_overrides, load_config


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
    parser.add_argument(
        "--checkpoint-selection",
        choices=CHECKPOINT_SELECTIONS,
        default="final",
        help="Use validation-only per-epoch selection or retain the final epoch.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable dotted YAML config override, for example model.hidden_dim=32.",
    )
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
    parser.add_argument(
        "--pretrain-checkpoint",
        help="Optional multitask_pretrain initialization parent for the student stage.",
    )
    parser.add_argument(
        "--pretrain-checkpoint-sha256",
        help="Required expected SHA-256 when --pretrain-checkpoint is supplied.",
    )
    args = parser.parse_args()
    if args.paper_eligible:
        parser.error(
            "legacy staged training cannot self-declare paper eligibility; "
            "validate evidence separately after execution"
        )
    try:
        cfg = apply_overrides(load_config(args.config), args.overrides)
    except ValueError as error:
        parser.error(str(error))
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
        pretrain_checkpoint=args.pretrain_checkpoint,
        pretrain_checkpoint_sha256=args.pretrain_checkpoint_sha256,
        checkpoint_selection=args.checkpoint_selection,
    )
    print(f"wrote {args.out} rows={len(rows)}")


if __name__ == "__main__":
    main()
