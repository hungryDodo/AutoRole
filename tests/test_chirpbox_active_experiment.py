from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT
from autorole.data.chirpbox_active_experiment import (
    ACTION_SELECTORS,
    DECODERS,
    load_experiment_config,
    run_active_monitoring_experiment,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/chirpbox_active_link_monitoring.yaml"
RUNNER = ROOT / "scripts/data/run_chirpbox_active_monitoring.py"


def _trace(fit_steps: int = 10, select_steps: int = 3) -> ChirpBoxTrace:
    steps = fit_steps + select_steps
    matrices = np.empty((steps, NODE_COUNT, NODE_COUNT), dtype=np.float64)
    temperatures = np.empty((steps, NODE_COUNT), dtype=np.float64)
    for step in range(steps):
        node = np.arange(NODE_COUNT)
        base = 0.55 + 0.17 * np.sin(0.29 * step + 0.21 * node)
        matrix = np.tile(base[None, :], (NODE_COUNT, 1))
        matrix += 0.08 * np.cos(0.17 * step + 0.13 * node[:, None])
        matrix[:, 5] += 0.16 * np.sin(0.77 * step)
        matrices[step] = np.clip(matrix, 0.0, 1.0)
        np.fill_diagonal(matrices[step], 1.0)
        temperatures[step] = 18.0 + 0.15 * step + node * 0.08
    phases = ("fit",) * fit_steps + ("mechanism_select",) * select_steps
    return ChirpBoxTrace(
        timestamps_utc=np.arange(steps, dtype=np.int64) * 7200 + 1_620_000_000,
        local_times=tuple(f"2021-05-{step + 1:02d} 00:00:00" for step in range(steps)),
        phases=phases,
        temperatures_c=temperatures,
        prr_receiver_by_transmitter=matrices,
        metadata={
            "file_sha256": "f" * 64,
            "source_rows": steps,
            "fixed_stratum_rows": steps,
        },
    )


def test_experiment_freezes_one_action_trace_across_every_decoder() -> None:
    config = load_experiment_config(CONFIG)
    config["root_cause_factorial"]["route_voi"]["antithetic_samples"] = 4
    config["root_cause_factorial"]["paired_block_bootstrap_replicates"] = 50
    result = run_active_monitoring_experiment(_trace(), config)

    assert len(result["rows"]) == len(ACTION_SELECTORS) * len(DECODERS) == 27
    for selector in ACTION_SELECTORS:
        rows = [row for row in result["rows"] if row["selector"] == selector]
        assert len(rows) == 3
        assert len({row["action_sha256"] for row in rows}) == 1
        assert len({row["summary"]["selected_probe_columns"] for row in rows}) == 1
        assert len({row["summary"]["probe_packet_transmissions"] for row in rows}) == 1
    assert not result["actions"]["oracle_mse"]["admission_eligible"]
    assert not result["actions"]["oracle_route"]["admission_eligible"]
    assert result["source"]["later_ranges_opened"] is False
    assert all(np.isfinite(row["relative_gain"]) for row in result["comparisons"].values())
    assert result["decision"]["status"] in {
        "OPEN_DEVELOPMENT_REPLICATION",
        "CONTINUE_CAUSAL_MECHANISM_REWORK",
        "REJECT_CHIRPBOX_ACTIVE_MONITORING_TASK",
    }


def test_config_mutation_is_rejected(tmp_path: Path) -> None:
    value = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    value["root_cause_factorial"]["route_voi"]["antithetic_samples"] = 30
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    with pytest.raises(ValueError, match="factorial changed"):
        load_experiment_config(path)


def test_runner_default_is_source_and_write_free(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("chirpbox_active_runner", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main([]) == 0
    value = __import__("json").loads(capsys.readouterr().out)
    assert value == {
        "hardware": False,
        "later_ranges_opened": False,
        "ready": True,
        "scientific_run": False,
        "source_opened": False,
        "training": False,
        "writes_output": False,
    }


def test_experiment_files_remain_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/chirpbox_active_experiment.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
