from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/run_p1r_opportunity_pair_replay.py"
SPEC = importlib.util.spec_from_file_location("p1r_opportunity_pair_replay", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _core(*, learned: float, outcome: str) -> dict:
    static = 1.0
    oracle = 0.8
    learned_gain = (static - learned) / static
    oracle_gain = (static - oracle) / static
    recovery = learned_gain / oracle_gain
    winning = learned < static
    runs = {
        f"S{subject}-{name}": {"learned": learned, "train_static": static}
        for subject in (1, 2)
        for name in runner.RUN_NAMES
    }
    folds = {
        name: {"learned": learned, "train_static": static}
        for name in runner.RUN_NAMES
    }
    metrics = {
        "learned_relative_gain": learned_gain,
        "oracle_relative_gain": oracle_gain,
        "oracle_headroom_recovery_fraction": recovery,
        "schedule_shift_retained_positive_gain": 0.2,
    }
    counts = {
        "subject_runs": 12,
        "outer_folds": 6,
        "correlated_subject_run_target_groups": 60,
        "schedule_shift_replicates": 256,
        "run_wins": 12 if winning else 0,
        "fold_wins": 6 if winning else 0,
    }
    config, _ = runner.load_config()
    checks = runner._expected_checks(metrics, counts, config["gate"])
    checks["all"] = all(checks.values())
    return {
        "schema": "autorole.opportunity-pair-interaction-result.unbound.v3",
        "evidence_scope": "in_memory_s1_s2_nested_oof_pair_interaction_unbound_v3",
        "unbound_outcome": outcome,
        "metrics_by_arm": {
            "local": 1.1,
            "train_static": static,
            "round_robin": 1.05,
            "learned": learned,
            "identity_only": 1.0,
            "clock_only": 1.0,
            "target_aware_oracle": oracle,
        },
        "metrics": metrics,
        "reference_arm": "train_static",
        "counts": counts,
        "checks": checks,
        "run_metrics": runs,
        "fold_metrics": folds,
        "scientific_flags": {
            "input_declared_s1_s2_subjects_only": True,
            "target_aware_oracle_deployable": False,
            "core_performed_file_io": False,
        },
        "hashes": {"input_trace_sha256": config["historical_core"]["input_trace_sha256"]},
    }


def test_config_freezes_historical_core_and_subject_boundary(tmp_path: Path) -> None:
    config, raw = runner.load_config()
    assert config["source"]["allowed_subjects"] == [1, 2]
    assert config["source"]["forbidden_subjects"] == [3, 4]
    assert config["historical_core"]["commit"].startswith("2f7fe6c")

    changed = yaml.safe_load(raw)
    changed["method"]["embedding_dim"] = 3
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="method changed"):
        runner.load_config(path)


def test_core_validator_derives_pass_and_fail_without_trusting_flags() -> None:
    config, _ = runner.load_config()
    passing = _core(learned=0.96, outcome="PASS")
    assert runner.validate_core_result(passing, config) == config["decision"]["pass"]

    failing = _core(learned=1.02, outcome="FAIL")
    assert runner.validate_core_result(failing, config) == config["decision"]["fail"]
    attacked = deepcopy(failing)
    attacked["counts"]["run_wins"] = 12
    with pytest.raises(ValueError, match="coverage counts"):
        runner.validate_core_result(attacked, config)


def test_dry_run_is_data_free_and_write_free(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [
            str(ROOT / ".venv/bin/python"),
            str(SCRIPT),
            "--dry-run",
            "--data-root",
            str(tmp_path / "missing-data"),
            "--output-json",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["allowed_subjects"] == [1, 2]
    assert payload["forbidden_subjects"] == [3, 4]
    assert payload["writes_output"] is False
    assert output.exists() is False
