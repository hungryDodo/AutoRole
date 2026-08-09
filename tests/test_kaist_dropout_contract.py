from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.types import load_sensor_graph
from autorole.train.kaist_dropout_contract import (
    kaist_dropout_plan,
    load_kaist_dropout_contract,
)
from autorole.train.kaist_dropout_gate import describe_kaist_dropout_gate


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/kaist_persistent_dropout_gate_v1.yaml"


def test_real_kaist_dropout_contract_dry_run_is_write_free() -> None:
    output = ROOT / "runs/kaist_dynamicity/_exploratory/persistent_dropout_gate_v1.json"
    before = output.read_bytes() if output.exists() else None
    command = [sys.executable, str(ROOT / "scripts/run_kaist_dropout_gate.py")]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    repeated = subprocess.run(command, check=True, capture_output=True, text=True)
    assert first.stdout == repeated.stdout
    assert '"dry_run": true' in first.stdout
    after = output.read_bytes() if output.exists() else None
    assert after == before


def test_kaist_dropout_plan_rejects_contract_or_config_substitution() -> None:
    contract, provenance = load_kaist_dropout_contract(CONTRACT)
    changed = deepcopy(contract)
    changed["gate"]["min_local_bid_relative_gain_over_static"] = 0.01
    with pytest.raises(ValueError, match="changed after validation"):
        kaist_dropout_plan(changed, provenance)

    changed_provenance = dict(provenance)
    changed_provenance["resolved_config"] = replace(
        provenance["resolved_config"], local_bid_gain_min=0.01
    )
    with pytest.raises(ValueError, match="resolved config changed"):
        kaist_dropout_plan(contract, changed_provenance)


def test_kaist_dropout_plan_rejects_output_traversal(tmp_path: Path) -> None:
    payload = CONTRACT.read_text(encoding="utf-8").replace(
        "runs/kaist_dynamicity/_exploratory/persistent_dropout_gate_v1.json",
        "runs/kaist_dynamicity/_exploratory/../escaped.json",
    )
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(payload, encoding="utf-8")
    contract, provenance = load_kaist_dropout_contract(contract_path)
    with pytest.raises(ValueError, match="escapes"):
        kaist_dropout_plan(contract, provenance)


def test_kaist_dropout_description_never_indexes_test_values() -> None:
    contract, provenance = load_kaist_dropout_contract(CONTRACT)
    plan = kaist_dropout_plan(contract, provenance)
    data = load_sensor_graph(plan["source"]["processed"], normalize=True)
    baseline = describe_kaist_dropout_gate(data, provenance["resolved_config"])
    data.x[data.split.test] = np.nan
    poisoned = describe_kaist_dropout_gate(data, provenance["resolved_config"])
    assert poisoned == baseline
    assert poisoned["held_out_test_consulted"] is False
