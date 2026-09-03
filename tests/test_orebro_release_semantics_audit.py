from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from autorole.data.orebro_3dsen import (
    CONDITIONS,
    NODE_IDS,
    Orebro3DSENData,
    OrebroExperiment,
    derived_cell_center_coordinates_m,
    nominal_grid_edges,
)
from autorole.data.orebro_release_semantics_audit import (
    audit_experiment,
    run_orebro_release_semantics_audit,
)
from autorole.data.orebro_release_semantics_audit_config import (
    load_orebro_release_semantics_audit_config,
    load_orebro_release_semantics_audit_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_semantics_audit.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_semantics_audit.py"


def _experiment(experiment_id: int, *, held: bool) -> OrebroExperiment:
    condition = next(item for item in CONDITIONS if item.experiment_id == experiment_id)
    timestamps = np.arange(0.0, 604.0, 0.5)
    concentration = np.empty((len(timestamps), len(NODE_IDS)), dtype=np.float32)
    for node in range(len(NODE_IDS)):
        concentration[:, node] = 0.001 * node + 0.0001 * np.arange(len(timestamps))
    if held:
        selected = (timestamps >= 500.0) & (timestamps < 600.0)
        concentration[selected] = concentration[np.flatnonzero(selected)[0] - 1]
        concentration[timestamps >= 600.0] += 1.0
    else:
        concentration[timestamps >= 600.0] += np.linspace(0.0, 0.2, len(NODE_IDS))
    zeros4 = np.zeros((len(timestamps), 4), dtype=np.float32)
    zeros = np.zeros(len(timestamps), dtype=np.float32)
    phase = np.where(timestamps < 600.0, 0, 1).astype(np.int8)
    for array in (timestamps, concentration, zeros4, zeros, phase):
        array.setflags(write=False)
    return OrebroExperiment(
        condition=condition,
        timestamps_s=timestamps,
        concentration_ppm=concentration,
        temperature_deg_c=zeros4,
        humidity_percent=zeros4,
        wind_direction_deg=zeros,
        wind_speed_m_s=zeros,
        protocol_phase=phase,
    )


def _audit(experiment: OrebroExperiment) -> dict[str, object]:
    return audit_experiment(
        experiment,
        baseline_start_s=0.0,
        release_start_s=600.0,
        constant_run_minimum_s=60.0,
        minimum_flagged_node_fraction=0.5,
        final_baseline_window_s=60.0,
        maximum_network_change_rate=0.1,
        boundary_window_s=2.0,
        concentration_jump_ppm=0.1,
    )


def test_pre_release_hold_flag_does_not_depend_on_post_release_values() -> None:
    held = _experiment(9, held=True)
    row = _audit(held)
    changed = held.concentration_ppm.copy()
    changed[held.timestamps_s >= 600.0] = -999.0
    changed.setflags(write=False)
    poisoned = _audit(replace(held, concentration_ppm=changed))
    assert row["pre_release_quality_flag"] is True
    assert poisoned["pre_release_quality_flag"] is True
    assert row["nodes_with_exact_constant_run_at_least_threshold"] == len(NODE_IDS)
    assert row["network_change_rate_final_baseline_window"] == 0.0
    assert row["release_boundary_mean_jump_ppm"] != poisoned["release_boundary_mean_jump_ppm"]


def test_clean_varying_baseline_is_not_flagged() -> None:
    row = _audit(_experiment(1, held=False))
    assert row["pre_release_quality_flag"] is False
    assert row["nodes_with_exact_constant_run_at_least_threshold"] == 0
    assert row["network_change_rate_final_baseline_window"] == 1.0


def test_full_audit_preserves_flagged_stream_as_stress_evidence() -> None:
    config = load_orebro_release_semantics_audit_config(CONFIG)
    experiments = tuple(
        _experiment(experiment_id, held=experiment_id == 9)
        for experiment_id in (1, 2, 3, 6, 8, 9, 5, 7)
    )
    data = Orebro3DSENData(
        experiments=experiments,
        opened_partitions=("train", "validation"),
        unopened_experiment_ids=(4, 10),
        node_ids=NODE_IDS,
        coordinates_m=derived_cell_center_coordinates_m(),
        edge_index=nominal_grid_edges(),
        source_manifest={"fixture": True},
    )
    result = run_orebro_release_semantics_audit(data, config)
    assert result["summary"]["flagged_experiment_ids"] == [9]
    assert result["summary"]["primary_continuous_onset_train_experiment_ids"] == [1, 2, 3, 6, 8]
    assert "RETAIN_AS_DATA_QUALITY_STRESS_EVIDENCE" in result["decision"]


def test_config_and_runner_are_fail_closed_and_nonwriting(monkeypatch, capsys) -> None:
    config = load_orebro_release_semantics_audit_config(CONFIG)
    assert config["boundaries"]["test_experiments_opened"] is False
    bad = CONFIG.read_text(encoding="utf-8").replace(
        "maximum_network_change_rate: 0.1", "maximum_network_change_rate: 0.2"
    )
    with pytest.raises(ValueError, match="quality rule"):
        load_orebro_release_semantics_audit_config_text(bad)
    spec = importlib.util.spec_from_file_location("orebro_semantics_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_config_bytes", lambda *_args, **_kwargs: CONFIG.read_bytes())
    assert module.main([]) == 0
    stdout = capsys.readouterr().out
    assert '"scientific_run": false' in stdout
    assert '"writes_output": false' in stdout
