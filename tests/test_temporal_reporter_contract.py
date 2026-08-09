from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.train.temporal_reporter_contract import (
    load_temporal_reporter_contract,
    temporal_reporter_plan,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/metropt_temporal_reporter_gate_v1.yaml"


def test_real_temporal_reporter_contract_dry_run_is_write_free() -> None:
    output = ROOT / "runs/metropt_dynamicity/_exploratory/temporal_reporter_gate_v1.json"
    before = output.read_bytes() if output.exists() else None
    command = [
        sys.executable,
        str(ROOT / "scripts/run_temporal_reporter_gate.py"),
        "--contract",
        str(CONTRACT),
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    repeated = subprocess.run(command, check=True, capture_output=True, text=True)

    assert first.stdout == repeated.stdout
    assert '"dry_run": true' in first.stdout
    after = output.read_bytes() if output.exists() else None
    assert after == before


def test_temporal_reporter_plan_rejects_contract_or_config_substitution() -> None:
    contract, provenance = load_temporal_reporter_contract(CONTRACT)
    changed_contract = deepcopy(contract)
    changed_contract["gate"]["min_oracle_relative_macro_rmse_gain_over_static"] = 0.99
    with pytest.raises(ValueError, match="changed after validation"):
        temporal_reporter_plan(changed_contract, provenance)

    changed_provenance = dict(provenance)
    changed_provenance["resolved_config"] = replace(
        provenance["resolved_config"], oracle_relative_gain_min=0.99
    )
    with pytest.raises(ValueError, match="resolved config changed"):
        temporal_reporter_plan(contract, changed_provenance)


def test_temporal_reporter_plan_rejects_output_traversal(tmp_path: Path) -> None:
    payload = CONTRACT.read_text(encoding="utf-8").replace(
        "runs/metropt_dynamicity/_exploratory/temporal_reporter_gate_v1.json",
        "runs/metropt_dynamicity/_exploratory/../escaped.json",
    )
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(payload, encoding="utf-8")
    contract, provenance = load_temporal_reporter_contract(contract_path)

    with pytest.raises(ValueError, match="escapes"):
        temporal_reporter_plan(contract, provenance)
