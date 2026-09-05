from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data.beijing_pm25_loss_sensitivity import (
    EXPECTED_DECODERS,
    EXPECTED_SEEDS,
    _bootstrap_gain,
    load_loss_sensitivity_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/beijing_pm25_loss_sensitivity.yaml"


def test_loss_sensitivity_config_freezes_bounded_parallel_matrix() -> None:
    config = load_loss_sensitivity_config(CONFIG)
    json.dumps(config, allow_nan=False)
    assert config["loss"]["transport_seeds"] == list(EXPECTED_SEEDS)
    assert tuple(config["matrix"]["event_decoders"]) == EXPECTED_DECODERS
    assert config["matrix"]["expected_rows"] == 2 * len(EXPECTED_SEEDS) * 4
    assert config["source"]["reserved_evaluation_opened"] is False
    assert config["limits"]["consumed_audit_opened_by_this_run"] is False
    assert config["loss"]["evidence_class"].endswith("not_native_radio")


@pytest.mark.parametrize(
    "section,field",
    [
        ("loss", "attempt_success_probability"),
        ("loss", "max_retries"),
        ("loss", "transport_seeds"),
        ("matrix", "event_decoders"),
        ("source", "reserved_evaluation_opened"),
    ],
)
def test_loss_sensitivity_config_rejects_boundary_mutation(
    tmp_path: Path, section: str, field: str,
) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    current = value[section][field]
    if isinstance(current, bool):
        value[section][field] = not current
    elif isinstance(current, float):
        value[section][field] = current - 0.1
    else:
        value[section][field] = current[:-1]
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_loss_sensitivity_config(path)


def test_paired_bootstrap_is_deterministic_and_directional() -> None:
    reference = [2.0 + index * 0.01 for index in range(12)]
    candidate = [value * 0.7 for value in reference]
    left = _bootstrap_gain(candidate, reference, 17)
    right = _bootstrap_gain(candidate, reference, 17)
    assert left == right
    assert left[0] == pytest.approx(0.3)
    assert left[1] == pytest.approx(0.3)


def test_loss_sensitivity_runner_dry_run_is_source_and_write_free() -> None:
    output = ROOT / "outputs/p1r_beijing/beijing_pm25_loss_sensitivity_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_beijing_pm25_loss_sensitivity.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(completed.stdout) == {
        "hardware": False,
        "matrix_rows": 64,
        "ready": True,
        "reserved_evaluation_opened": False,
        "scientific_run": False,
        "training": False,
        "writes_output": False,
    }
    assert (output.read_bytes() if output.exists() else None) == before
