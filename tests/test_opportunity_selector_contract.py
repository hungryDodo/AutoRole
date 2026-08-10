from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.train.opportunity_selector_contract import (
    _output_path,
    load_opportunity_selector_contract,
    opportunity_selector_plan,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/opportunity_local_selector_gate_v1.yaml"
CLI = ROOT / "scripts/run_opportunity_selector_gate.py"


def test_real_selector_plan_is_deterministic_and_dry() -> None:
    contract, provenance = load_opportunity_selector_contract(CONTRACT)
    first = opportunity_selector_plan(contract, provenance)
    repeated = opportunity_selector_plan(contract, provenance)

    assert first == repeated
    assert first["authorized_subjects"] == [1, 2]
    assert first["s3_reused"] is False
    assert first["s4_opened"] is False
    assert first["held_out_test_consulted"] is False
    assert first["ready_to_execute"] is True
    assert first["upstream"]["result_sha256"] == contract["authorization"][
        "upstream_result_sha256"
    ]
    assert contract["on_failure"] == "reject_v1_shared_additive_scalar_bidder_only"


def test_cli_dry_plan_is_deterministic_and_write_free() -> None:
    output = ROOT / "runs/opportunity/_exploratory/opportunity_local_selector_gate_v1.json"
    before = output.read_bytes() if output.exists() else None
    command = [sys.executable, str(CLI)]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    repeated = subprocess.run(command, check=True, capture_output=True, text=True)

    assert first.stdout == repeated.stdout
    assert '"archive_members_opened": false' in first.stdout
    assert '"ready_to_execute": true' in first.stdout
    assert (output.read_bytes() if output.exists() else None) == before


def test_plan_rejects_post_load_contract_drift() -> None:
    contract, provenance = load_opportunity_selector_contract(CONTRACT)
    changed = deepcopy(contract)
    changed["gate"]["min_learned_relative_gain"] = 0.0
    with pytest.raises(ValueError, match="changed after validation"):
        opportunity_selector_plan(changed, provenance)


def test_plan_rejects_provenance_substitution() -> None:
    contract, provenance = load_opportunity_selector_contract(CONTRACT)
    changed = dict(provenance, sha256="0" * 64)
    with pytest.raises(ValueError, match="changed after validation"):
        opportunity_selector_plan(contract, changed)


def test_output_traversal_is_rejected(tmp_path: Path) -> None:
    contract, provenance = load_opportunity_selector_contract(CONTRACT)
    changed = deepcopy(contract)
    changed["output"]["result"] = "runs/opportunity/_exploratory/../escaped.json"
    with pytest.raises(ValueError):
        opportunity_selector_plan(changed, provenance)

    for escaped in (
        Path("runs/opportunity/_exploratory/../escaped.json"),
        ROOT / "absolute.json",
    ):
        direct = deepcopy(contract)
        direct["output"]["result"] = str(escaped)
        with pytest.raises(ValueError, match="escapes"):
            _output_path(direct, ROOT)

    outside = tmp_path / "outside"
    link = tmp_path / "runs/opportunity/_exploratory/selector-link"
    outside.mkdir(parents=True, exist_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    try:
        direct = deepcopy(contract)
        direct["output"]["result"] = str(link.relative_to(tmp_path) / "escaped.json")
        with pytest.raises(ValueError, match="escapes"):
            _output_path(direct, tmp_path)
    finally:
        link.unlink()
