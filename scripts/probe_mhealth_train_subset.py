#!/usr/bin/env python3
"""Read-only readiness probe for the source-bound MHEALTH design subjects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.mhealth_train_subset import (  # noqa: E402
    ARCHIVE_SHA256, ARCHIVE_SIZE_BYTES, OUTCOME_CLOSED_SUBJECTS,
    TRAIN_ONLY_SUBJECTS, load_mhealth_train_subset,
)

DEFAULT_ARCHIVE = (
    Path.home() / "projects/datasets/mhealth/_downloads/mhealth+dataset.zip"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--max-rows-per-subject", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        result = {
            "ready": True, "archive": str(args.archive),
            "expected_sha256": ARCHIVE_SHA256,
            "expected_bytes": ARCHIVE_SIZE_BYTES,
            "actual_payload_opened": False,
            "design_subjects": list(TRAIN_ONLY_SUBJECTS),
            "outcome_closed_subjects": list(OUTCOME_CLOSED_SUBJECTS),
            "hardware": False,
        }
    else:
        data = load_mhealth_train_subset(
            args.archive, max_rows_per_subject=args.max_rows_per_subject)
        result = {
            "ready": True, "shape": list(data.values.shape),
            "rows": int(len(data.values)),
            "segments": int(len(np.unique(data.segment_ids))),
            "activity_ids": data.metadata["activity_ids"],
            "opened_subjects": data.metadata["opened_subjects"],
            "outcome_closed_subjects": data.metadata["outcome_closed_subjects"],
            "outcome_closed_members_opened": False,
            "subject_stats": data.metadata["subject_stats"],
            "hardware": False,
        }
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
