from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_context_feature_experiment import (
    ACTIONS, _select_group, load_context_feature_config,
)
from autorole.data.beijing_pm25_context_features import FEATURE_GROUPS
from autorole.data.beijing_pm25_task_value_replication import DECODERS, EXPECTED_SEEDS, RANGES


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_context_feature_attribution.yaml"


def _checks(passing: tuple[str, ...]) -> dict[str, dict[str, dict[str, bool]]]:
    return {
        group: {decoder: {"paired_replication": group in passing} for decoder in DECODERS}
        for group in FEATURE_GROUPS
    }


def test_config_freezes_parallel_groups_parent_and_closed_fresh_boundary(tmp_path: Path) -> None:
    config = load_context_feature_config(CONFIG)
    assert tuple(config["matrix"]["ranges"]) == RANGES
    assert tuple(config["matrix"]["action_families"]) == ACTIONS
    assert tuple(config["transport"]["transport_seeds"]) == EXPECTED_SEEDS
    assert config["matrix"]["expected_rows_total"] == 192
    assert config["source"]["fresh_evaluation_reopened"] is False
    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["limits"]["naive_silence_is_approximate_not_exact_mmse"] = False
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_context_feature_config(path)


def test_selection_uses_smallest_predeclared_passing_feature_group() -> None:
    none = _checks(())
    assert _select_group(none, none) is None
    broad = _checks(("portable_plus_calendar", "full_context"))
    assert _select_group(broad, broad) == "portable_plus_calendar"
    selection = _checks(("portable_local_state", "full_context"))
    audit = _checks(("full_context",))
    assert _select_group(selection, audit) == "full_context"


def test_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_context_feature_attribution.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "consumed_audit_reopened": True, "fresh_year_reopened": False,
        "hardware": False, "ready": True, "rows_per_range": 96,
        "rows_total": 192, "scientific_run": False, "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
