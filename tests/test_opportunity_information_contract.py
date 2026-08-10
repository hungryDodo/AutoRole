from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.train.opportunity_information_contract import (
    _output_paths,
    load_opportunity_information_contract,
    opportunity_information_plan,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/opportunity_information_gate_v1.yaml"
CLI = ROOT / "scripts/run_opportunity_information_gate.py"


def test_real_contract_dry_run_is_deterministic_and_write_free() -> None:
    outputs = (
        ROOT / "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.npz",
        ROOT / "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.json",
        ROOT / "runs/opportunity/_exploratory/opportunity_information_gate_v1.json",
    )
    before = {path: path.read_bytes() if path.exists() else None for path in outputs}
    command = [sys.executable, str(CLI)]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    repeated = subprocess.run(command, check=True, capture_output=True, text=True)

    assert first.stdout == repeated.stdout
    assert '"dry_run": true' in first.stdout
    assert '"archive_members_opened": false' in first.stdout
    assert {path: path.read_bytes() if path.exists() else None for path in outputs} == before


def test_plan_rejects_contract_or_resolved_config_substitution() -> None:
    contract, provenance = load_opportunity_information_contract(CONTRACT)
    changed = deepcopy(contract)
    changed["gate"]["min_oracle_relative_gain"] = 0.0
    with pytest.raises(ValueError, match="changed after validation"):
        opportunity_information_plan(changed, provenance)

    changed_provenance = dict(provenance)
    changed_provenance["resolved_config"] = replace(
        provenance["resolved_config"], min_oracle_relative_gain=0.0
    )
    with pytest.raises(ValueError, match="resolved config changed"):
        opportunity_information_plan(contract, changed_provenance)


def test_output_paths_reject_parent_or_absolute_escape(tmp_path: Path) -> None:
    contract, _ = load_opportunity_information_contract(CONTRACT)
    for escaped in (
        "runs/opportunity/_exploratory/../escaped.json",
        str(tmp_path / "absolute.json"),
    ):
        changed = deepcopy(contract)
        changed["output"]["result"] = escaped
        with pytest.raises(ValueError, match="escapes"):
            _output_paths(changed, ROOT)


def test_plan_does_not_call_gate_archive_member_loader(monkeypatch) -> None:
    contract, provenance = load_opportunity_information_contract(CONTRACT)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry plan attempted to open an archive member")

    monkeypatch.setattr("autorole.data.opportunity._load_official_subjects", forbidden)
    plan = opportunity_information_plan(contract, provenance)
    assert plan["held_out_test_consulted"] is False
    assert plan["authorized_subjects"]["train_design"] == [1, 2]
    assert plan["authorized_subjects"]["validation_execute"] == [1, 2, 3]
