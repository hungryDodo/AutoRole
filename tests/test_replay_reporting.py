from __future__ import annotations

import json

from autorole.train.replay_reporting import (
    compact_replay_report,
    compact_replay_schedule_manifest,
)


def test_compact_replay_schedule_manifest_keeps_hash_contract() -> None:
    manifest = {
        "sha256": "a" * 64,
        "split": "train",
        "selection_seed": 7,
        "episodes": [{"start": 1}, {"start": 2}],
    }

    compact = compact_replay_schedule_manifest(manifest)

    assert "episodes" not in compact
    assert compact["sha256"] == manifest["sha256"]
    assert compact["episode_count"] == 2
    assert compact["episode_storage"] == (
        "regenerate_from_contract_and_verify_sha256"
    )


def test_compact_report_supports_single_schedule_and_is_idempotent(tmp_path) -> None:
    source = tmp_path / "report.json"
    report = {
        "schedule": {
            "sha256": "b" * 64,
            "split": "val",
            "episodes": [{"start": 1}],
        },
        "evaluation": {"auprc": 0.5},
    }
    source.write_text(json.dumps(report), encoding="utf-8")

    compact = compact_replay_report(
        report, source=str(source), source_sha256="c" * 64
    )
    repeated = compact_replay_report(
        compact, source=str(source), source_sha256="d" * 64
    )

    assert compact["schedule"]["episode_count"] == 1
    assert compact["evaluation"] == report["evaluation"]
    assert repeated == compact
