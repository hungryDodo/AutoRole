#!/usr/bin/env python3
"""Run a bounded design-subject-only DSADS source and adapter smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autorole.data.dsads import (  # noqa: E402
    ARCHIVE_SHA256,
    ARCHIVE_SIZE_BYTES,
    DESIGN_SUBJECTS,
    HELD_SUBJECTS,
    NODE_IDS,
    SAMPLE_RATE_HZ,
    load_dsads_design_subset,
)


DEFAULT_ARCHIVE = (
    Path.home()
    / "projects/datasets/dsads/_downloads/daily+and+sports+activities.zip"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--max-segments-per-subject", type=int, default=2)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        result = {
            "dataset_id": "dsads",
            "ready": True,
            "archive": str(args.archive),
            "expected_sha256": ARCHIVE_SHA256,
            "expected_bytes": ARCHIVE_SIZE_BYTES,
            "actual_payload_opened": False,
            "design_subjects": list(DESIGN_SUBJECTS),
            "held_subjects": list(HELD_SUBJECTS),
            "held_values_decoded_by_this_loader": False,
            "source_crc_audit_touched_all_members": True,
            "hardware": False,
            "writes": False,
        }
    else:
        data = load_dsads_design_subset(
            args.archive,
            max_segments_per_subject=args.max_segments_per_subject,
        )
        unique_segments = np.unique(data.segment_ids)
        result = {
            "dataset_id": "dsads",
            "ready": True,
            "decision": "READY_DSADS_DESIGN_SUBJECT_ADAPTER",
            "archive": str(args.archive),
            "archive_sha256": ARCHIVE_SHA256,
            "archive_bytes": ARCHIVE_SIZE_BYTES,
            "shape": list(data.values.shape),
            "samples": int(len(data.values)),
            "segments": int(len(unique_segments)),
            "activities": sorted(int(value) for value in np.unique(data.activity_ids)),
            "nodes": list(NODE_IDS),
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "opened_subjects": data.metadata["opened_subjects"],
            "opened_members": data.metadata["opened_members"],
            "subject_segment_counts": data.metadata["subject_segment_counts"],
            "held_subjects": data.metadata["held_subjects"],
            "held_values_decoded_by_this_loader": False,
            "source_crc_audit_touched_all_members": True,
            "claim_boundary": (
                "source-bound design-subject adapter readiness only; the source CRC audit "
                "decompressed every member, but this loader decoded values only for subjects "
                "1-5; no transfer, held-subject, radio, energy, role or hardware result"
            ),
            "hardware": False,
        }

    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output_json is not None and not args.dry_run:
        if args.output_json.exists():
            raise FileExistsError(args.output_json)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(encoded, encoding="utf-8")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
