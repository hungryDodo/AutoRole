from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.train.switched_reliability_contract import (
    load_switched_reliability_contract,
    switched_reliability_plan,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/switched_reliability_gate_v1.yaml"


def test_switched_reliability_dry_run_is_deterministic_and_write_free() -> None:
    output = ROOT / "runs/synthetic_dynamicity/_exploratory/switched_reliability_gate_v1.json"
    before = output.read_bytes() if output.exists() else None
    command = [sys.executable, str(ROOT / "scripts/run_switched_reliability_gate.py")]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    repeated = subprocess.run(command, check=True, capture_output=True, text=True)
    assert first.stdout == repeated.stdout
    assert '"dry_run": true' in first.stdout
    after = output.read_bytes() if output.exists() else None
    assert after == before


def test_contract_and_resolved_config_substitution_are_rejected() -> None:
    contract, provenance = load_switched_reliability_contract(CONTRACT)
    changed = deepcopy(contract)
    changed["gate"]["min_learned_gain_over_best_reference"] = 0.01
    with pytest.raises(ValueError, match="changed after validation|frozen v1"):
        switched_reliability_plan(changed, provenance)
    changed_provenance = dict(provenance)
    changed_provenance["resolved_config"] = replace(
        provenance["resolved_config"], learned_over_reference_min=0.01
    )
    with pytest.raises(ValueError, match="resolved config changed"):
        switched_reliability_plan(contract, changed_provenance)


def test_contract_rejects_output_traversal(tmp_path: Path) -> None:
    payload = CONTRACT.read_text(encoding="utf-8").replace(
        "runs/synthetic_dynamicity/_exploratory/switched_reliability_gate_v1.json",
        "runs/synthetic_dynamicity/_exploratory/../escaped.json",
    )
    path = tmp_path / "contract.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="frozen v1"):
        load_switched_reliability_contract(path)


def test_plan_reserves_but_never_instantiates_test_namespace() -> None:
    contract, provenance = load_switched_reliability_contract(CONTRACT)
    plan = switched_reliability_plan(contract, provenance)
    assert plan["description"]["test_namespace_instantiated"] is False
    assert plan["held_out_test_consulted"] is False
    assert plan["description"]["validation_target_steps"] == 1024
    assert set(plan["source_evidence"]) == {
        "kaist_dropout_model.py",
        "quant.py",
        "run_switched_reliability_gate.py",
        "switched_reliability_contract.py",
        "switched_reliability_model.py",
        "switched_reliability_gate.py",
        "switched_reliability_reporting.py",
        "uv.lock",
    }
    assert plan["numeric_runtime"]["numpy_version"] == "2.5.1"
