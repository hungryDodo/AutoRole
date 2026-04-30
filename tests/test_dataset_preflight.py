"""Tests for the dataset preflight CLI (Phase 2.2)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_sense.datasets.preflight import run_preflight

FIXTURE_ROOT = ROOT / "swarm_sense" / "datasets" / "fixtures"
UCI_HAR_FIXTURE = FIXTURE_ROOT / "uci_har_tiny"
WISDM_FIXTURE = FIXTURE_ROOT / "wisdm_tiny"


def test_preflight_uci_har_ok() -> None:
    result = run_preflight("uci_har", UCI_HAR_FIXTURE)
    assert result["ok"] is True
    assert result["layout"] in ("uci_har_standard", "uci_har_nested")
    assert "suggested_preprocess" in result
    assert "uci_har" in result["suggested_preprocess"]


def test_preflight_wisdm_ok() -> None:
    result = run_preflight("wisdm", WISDM_FIXTURE)
    assert result["ok"] is True
    assert result["layout"] == "wisdm_single_file"
    assert "suggested_preprocess" in result
    assert "wisdm" in result["suggested_preprocess"]


def test_preflight_missing_path() -> None:
    result = run_preflight("uci_har", Path("/nonexistent/path"))
    assert result["ok"] is False
    assert any("does not exist" in i for i in result["issues"])


def test_preflight_synthetic_is_ok() -> None:
    # Synthetic has no input path to check, so it should be trivially ok
    result = run_preflight("synthetic", Path("/dev/null"))
    assert result["ok"] is True
    assert result["layout"] == "synthetic"


def test_preflight_cli_uci_har() -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preflight",
        "--dataset", "uci_har",
        "--input", str(UCI_HAR_FIXTURE),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert "OK: True" in completed.stdout
    assert "uci_har" in completed.stdout
    assert "Layout:" in completed.stdout


def test_preflight_cli_wisdm() -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preflight",
        "--dataset", "wisdm",
        "--input", str(WISDM_FIXTURE),
    ]
    completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert "OK: True" in completed.stdout
    assert "wisdm" in completed.stdout


def test_preflight_cli_output_file(tmp_path: Path) -> None:
    out_path = tmp_path / "preflight_report.json"
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preflight",
        "--dataset", "uci_har",
        "--input", str(UCI_HAR_FIXTURE),
        "--out", str(out_path),
    ]
    subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert out_path.exists()
    report = json.loads(out_path.read_text())
    assert report["ok"] is True
    assert report["dataset_id"] == "uci_har"


def test_preflight_cli_missing_dataset() -> None:
    cmd = [
        sys.executable, "-m", "swarm_sense.datasets.preflight",
        "--dataset", "nonexistent_dataset",
        "--input", str(UCI_HAR_FIXTURE),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # Should fail — unknown dataset
    assert result.returncode != 0
