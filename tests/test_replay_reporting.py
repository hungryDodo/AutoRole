from __future__ import annotations

from autorole.train.replay_reporting import (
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
