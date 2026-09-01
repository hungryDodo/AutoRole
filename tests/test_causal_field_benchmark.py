from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from autorole.sim.causal_field_benchmark import (
    BASELINE_POLICIES,
    CausalFieldConfig,
    run_causal_field_benchmark,
)


ROOT = Path(__file__).resolve().parents[1]


def test_all_baselines_share_one_parameterized_causal_task() -> None:
    config = CausalFieldConfig(
        node_count=5,
        steps=8,
        horizon=2,
        topology="ring",
        seed=101,
        drop_probability=0.0,
        max_retries=1,
    )

    result = run_causal_field_benchmark(config)

    assert result["config"]["node_count"] == 5
    assert set(result["summary"]) == set(BASELINE_POLICIES)
    for policy in BASELINE_POLICIES:
        row = result["raw"][policy]
        assert len(row["step_localization_error"]) == config.steps
        assert len(row["selected_nodes"]) == config.steps
        assert row["network"]["logical_packets"] >= config.steps
        assert row["network"]["retry_attempts"] == 0


def test_benchmark_is_seed_deterministic_and_adaptive_uses_legal_horizons() -> None:
    config = CausalFieldConfig(
        node_count=10,
        steps=10,
        horizon="adaptive",
        topology="ring",
        seed=303,
        drop_probability=0.2,
        max_retries=1,
    )

    first = run_causal_field_benchmark(config, policies=("legal_heuristic",))
    second = run_causal_field_benchmark(config, policies=("legal_heuristic",))

    assert first == second
    horizons = first["raw"]["legal_heuristic"]["selected_hops"]
    assert set(horizons).issubset({0, 1, 2, 3})
    assert len(horizons) == config.steps


def test_cli_writes_summary_and_raw_json(tmp_path: Path) -> None:
    output = tmp_path / "causal-field.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/sim/run_causal_field_benchmark.py"),
        "--nodes",
        "5",
        "--hops",
        "1",
        "--steps",
        "4",
        "--policies",
        "best_static",
        "periodic",
        "legal_heuristic",
        "global_oracle",
        "h_hop_causal_oracle",
        "--drop-probability",
        "0",
        "--output-json",
        str(output),
    ]

    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    stdout = json.loads(completed.stdout)
    retained = json.loads(output.read_text(encoding="utf-8"))

    assert stdout["runs"] == 1
    assert stdout["output_json"] == str(output)
    assert len(retained["runs"]) == 1
    assert set(retained["runs"][0]["summary"]) == set(BASELINE_POLICIES)


def test_cli_dry_run_expands_n_and_h_matrix() -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts/sim/run_causal_field_benchmark.py"),
        "--nodes",
        "5",
        "10",
        "20",
        "--hops",
        "0",
        "1",
        "2",
        "3",
        "adaptive",
        "--dry-run",
    ]

    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    plan = json.loads(completed.stdout)

    assert plan["dry_run"] is True
    assert len(plan["matrix"]) == 15
    assert plan["policies"] == list(BASELINE_POLICIES)
