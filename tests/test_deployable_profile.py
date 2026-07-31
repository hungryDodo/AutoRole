from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.train.deployable_profile import (
    DeployableCandidate,
    pareto_names,
    parse_candidate,
    resource_rows,
    summarize_candidate,
)


ROOT = Path(__file__).resolve().parents[1]


def test_candidate_parse_and_summary_keep_test_out_of_selection() -> None:
    candidate = parse_candidate("deep:h=12,se=8,me=4,m=3,d=4")
    assert candidate.shape["state_depth"] == 4
    runs = [
        {
            "seed": 1,
            "autorole_val_auprc": 0.8,
            "qat_val_auprc": 0.75,
            "qat_val_calibrated_f1": 0.7,
            "qat_test_auprc": 0.1,
            "qat_test_calibrated_f1": 0.2,
        },
        {
            "seed": 2,
            "autorole_val_auprc": 0.9,
            "qat_val_auprc": 0.85,
            "qat_val_calibrated_f1": 0.8,
            "qat_test_auprc": 0.99,
            "qat_test_calibrated_f1": 0.95,
        },
    ]
    summary = summarize_candidate(candidate, runs)
    assert summary["mean_qat_val_auprc"] == 0.8
    assert summary["mean_qat_val_auprc_delta"] == pytest.approx(-0.05)


def test_resource_index_and_pareto_use_exact_shapes() -> None:
    small = DeployableCandidate("small", 8, 8, 8)
    large = DeployableCandidate("large", 16, 16, 16)
    report = {
        "candidates": [
            {"shape": small.shape, "build_passed": True, "candidate_id": "small"},
            {"shape": large.shape, "build_passed": False, "candidate_id": "large"},
        ]
    }
    indexed = resource_rows(report)
    assert len(indexed) == 1
    rows = [
        {
            "candidate": "small",
            "mean_qat_val_auprc": 0.8,
            "flash_bytes": 10,
            "estimated_macs_per_decision": 10,
            "estimated_inference_scratch_bytes": 10,
        },
        {
            "candidate": "dominated",
            "mean_qat_val_auprc": 0.7,
            "flash_bytes": 11,
            "estimated_macs_per_decision": 11,
            "estimated_inference_scratch_bytes": 11,
        },
        {
            "candidate": "quality",
            "mean_qat_val_auprc": 0.9,
            "flash_bytes": 20,
            "estimated_macs_per_decision": 20,
            "estimated_inference_scratch_bytes": 20,
        },
    ]
    assert pareto_names(rows) == ["small", "quality"]


def test_profile_cli_dry_run_is_non_mutating(tmp_path: Path) -> None:
    out = tmp_path / "profile"
    command = [
        sys.executable,
        str(ROOT / "scripts/profile_deployable_models.py"),
        "--candidate",
        "tiny:h=4,se=4,me=4",
        "--seeds",
        "1",
        "--out",
        str(out),
        "--dry-run",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    assert payload["candidates"][0]["name"] == "tiny"
    assert not out.exists()
