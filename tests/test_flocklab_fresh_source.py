from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.flocklab_fresh_source import (
    DECEMBER_ARCHIVE_BYTES,
    DECEMBER_ARCHIVE_MD5,
    DECEMBER_ARCHIVE_NAME,
    DECEMBER_ARCHIVE_URL,
    load_fresh_flocklab_config,
    profile_fresh_flocklab_structure,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_kl_ucb_plus_december_confirmation.yaml"
SCRIPT = ROOT / "scripts/data/profile_flocklab_fresh_archive.py"


def _mutated_config(tmp_path: Path, mutate) -> Path:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutate(document)
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def test_fresh_config_freezes_official_outer_identity_and_scientific_gate() -> None:
    config = load_fresh_flocklab_config(CONFIG)
    assert config.archive_name == DECEMBER_ARCHIVE_NAME
    assert config.archive_url == DECEMBER_ARCHIVE_URL
    assert config.archive_md5 == DECEMBER_ARCHIVE_MD5
    assert config.archive_bytes == DECEMBER_ARCHIVE_BYTES
    assert len(config.required_node_ids) == 24
    assert config.cases == 6 and config.min_positive_cases == 4
    assert config.min_static_improvement == 0.15
    assert config.min_existing_feedback_improvement == 0.03


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda row: row["source"]["archive"].update(official_md5="0" * 32), "source identity"),
        (lambda row: row["source"].update(common_node_ids=[1, 2]), "source identity"),
        (lambda row: row["policy"].update(index="custom"), "policy changed"),
        (lambda row: row["evaluation"].update(min_static_improvement=0.0), "gate changed"),
        (lambda row: row["information_boundary"].update(forbidden=[]), "information boundary"),
    ],
)
def test_fresh_config_rejects_post_freeze_mutation(
    tmp_path: Path, mutate, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_fresh_flocklab_config(_mutated_config(tmp_path, mutate))


def test_structure_preflight_requires_the_exact_frozen_archive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        profile_fresh_flocklab_structure(
            tmp_path / DECEMBER_ARCHIVE_NAME,
            load_fresh_flocklab_config(CONFIG),
        )


def test_dry_run_does_not_open_or_write_fresh_data(tmp_path: Path) -> None:
    absent_root = tmp_path / "absent"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run",
            "--data-root",
            str(absent_root),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload == {
        "archive": DECEMBER_ARCHIVE_NAME,
        "archive_bytes": DECEMBER_ARCHIVE_BYTES,
        "hardware": False,
        "official_md5": DECEMBER_ARCHIVE_MD5,
        "opens_archive": False,
        "ready": True,
        "scientific_evaluation": False,
        "writes_output": False,
    }
    assert not absent_root.exists()
