from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_hybrid_attribution_experiment import (
    _passes,
    load_hybrid_attribution_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_hybrid_attribution.yaml"


def _comparison(gain: float, *, seeds: int = 8, days: int = 300) -> dict[str, object]:
    return {
        "mean_full_field_mse_gain": gain,
        "positive_transport_seeds": seeds,
        "paired_seed_bootstrap_95": [0.1, 0.2],
        "paired_daily_bootstrap_95": [0.05, 0.2],
        "positive_days": days,
        "day_count": 366,
    }


def test_attribution_config_freezes_parent_matrix_and_no_fresh_boundary(tmp_path: Path) -> None:
    config = load_hybrid_attribution_config(CONFIG)
    assert config["actions"]["expected_arms"] == 8
    assert config["actions"]["expected_rows_per_range"] == 64
    assert config["source"]["fresh_evaluation_reopened"] is False
    poisoned = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    poisoned["decision"]["loss_label_oracle_admission_eligible"] = True
    path = tmp_path / "poisoned.yaml"
    path.write_text(yaml.safe_dump(poisoned), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_hybrid_attribution_config(path)


def test_persistence_gate_requires_effect_seeds_and_days() -> None:
    config = load_hybrid_attribution_config(CONFIG)
    assert _passes(_comparison(0.20), config)
    assert not _passes(_comparison(0.14), config)
    assert not _passes(_comparison(0.20, seeds=5), config)
    assert not _passes(_comparison(0.20, days=243), config)
    poisoned = _comparison(0.20)
    poisoned["paired_seed_bootstrap_95"] = [-0.01, 0.2]
    assert not _passes(poisoned, config)


def test_attribution_default_cli_is_source_and_write_free(tmp_path: Path) -> None:
    script = ROOT / "scripts/data/run_beijing_pm25_hybrid_attribution.py"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(tmp_path / "missing")],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "arms": 8,
        "fresh_year_reopened": False,
        "hardware": False,
        "ready": True,
        "rows_per_range": 64,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert not (tmp_path / "missing").exists()
