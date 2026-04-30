from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from .registry import get_dataset_config, list_datasets


def plan_download(dataset_id: str, out_dir: Path, dry_run: bool) -> Dict[str, object]:
    cfg = get_dataset_config(dataset_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "dataset": cfg.dataset_id,
        "download_mode": "dry_run" if dry_run else cfg.download_mode,
        "source_url": cfg.source_url,
        "message": "No large dataset is downloaded in Phase 1. Use manual source URL and local placement.",
        "target_dir": str((out_dir / dataset_id).resolve()),
        "priority": cfg.priority,
    }

    plan_path = out_dir / f"{dataset_id}_download_plan.json"
    with plan_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwarmSense dataset download interface (dry-run/manual in Phase 1).")
    parser.add_argument("--dataset", required=True, choices=list_datasets())
    parser.add_argument("--out", required=True, help="Output directory for download plans.")
    parser.add_argument("--dry-run", action="store_true", default=False)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = plan_download(dataset_id=args.dataset, out_dir=Path(args.out), dry_run=args.dry_run)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
