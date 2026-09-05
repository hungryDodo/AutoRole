from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT
from autorole.data.chirpbox_active_factorial import build_action_trace
from autorole.data.chirpbox_active_monitoring import fit_link_dynamics
from autorole.data.chirpbox_active_rework import (
    _analog_rollout,
    _decode_low_rank,
    build_route_coverage_trace,
    fit_low_rank_decoder,
    fit_sequential_analog,
)
from autorole.data.chirpbox_active_rework_experiment import (
    load_rework_config,
    run_bounded_rework_experiment,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/chirpbox_active_link_monitoring.yaml"
RUNNER = ROOT / "scripts/data/run_chirpbox_active_rework.py"


def _trace(fit_steps: int, select_steps: int) -> ChirpBoxTrace:
    steps = fit_steps + select_steps
    matrices = np.empty((steps, NODE_COUNT, NODE_COUNT), dtype=np.float64)
    temperatures = np.empty((steps, NODE_COUNT), dtype=np.float64)
    nodes = np.arange(NODE_COUNT)
    for step in range(steps):
        latent = np.sin(0.31 * step + nodes * 0.17)
        matrix = 0.55 + 0.13 * latent[None, :] + 0.09 * np.cos(
            0.23 * step + nodes[:, None] * 0.19
        )
        matrix[:, 5] += 0.12 * np.sin(0.89 * step)
        matrix[:, 16] += 0.08 * np.cos(0.71 * step)
        matrices[step] = np.clip(matrix, 0.0, 1.0)
        np.fill_diagonal(matrices[step], 1.0)
        temperatures[step] = 20.0 + nodes * 0.1 + step * 0.02
    return ChirpBoxTrace(
        timestamps_utc=np.arange(steps, dtype=np.int64) * 7200 + 1_620_000_000,
        local_times=tuple(f"2021-05-{step + 1:02d} 00:00:00" for step in range(steps)),
        phases=("fit",) * fit_steps + ("mechanism_select",) * select_steps,
        temperatures_c=temperatures,
        prr_receiver_by_transmitter=matrices,
        metadata={
            "file_sha256": "a" * 64,
            "source_rows": steps,
            "fixed_stratum_rows": steps,
        },
    )


def _phase(trace: ChirpBoxTrace, start: int, phase: str) -> ChirpBoxTrace:
    return ChirpBoxTrace(
        timestamps_utc=trace.timestamps_utc[start:],
        local_times=trace.local_times[start:],
        phases=(phase,) * (trace.steps - start),
        temperatures_c=trace.temperatures_c[start:],
        prr_receiver_by_transmitter=trace.prr_receiver_by_transmitter[start:],
        metadata=trace.metadata,
    )


def test_low_rank_calibration_is_fit_only_and_replays_fixed_actions() -> None:
    whole = _trace(24, 5)
    fit = replace(whole, phases=("fit",) * whole.steps)
    calibration = fit_low_rank_decoder(
        fit, budget=4, train_fraction=0.7, ranks=(2, 4), noise_multipliers=(1.0, 2.0),
    )
    evaluate = _phase(whole, 24, "mechanism_select")
    action = build_action_trace(
        evaluate, calibration.dynamics, selector="cyclic",
        initial_matrix=fit.prr_receiver_by_transmitter[-1], budget=4,
    )
    arrays = _decode_low_rank(
        evaluate, calibration.dynamics, action.selected_columns,
        fit.prr_receiver_by_transmitter[-1], calibration.basis,
        calibration.specific_variance, calibration.observation_noise_multiplier,
    )

    assert calibration.rank in (2, 4)
    assert calibration.observation_noise_multiplier in (1.0, 2.0)
    assert len(calibration.validation_mse) == 4
    assert all(value.shape == (5,) and np.all(np.isfinite(value)) for value in arrays)


def test_route_coverage_is_current_and_future_matrix_blind() -> None:
    fit = replace(_trace(20, 0), phases=("fit",) * 20)
    evaluate = _phase(_trace(20, 5), 20, "mechanism_select")
    changed_values = evaluate.prr_receiver_by_transmitter.copy()
    changed_values[-1, :, 9] = 0.0
    changed_values[-1, 9, 9] = 1.0
    changed = replace(evaluate, prr_receiver_by_transmitter=changed_values)
    model = fit_link_dynamics(fit, decoder="ar1", budget=4)
    arguments = dict(
        dynamics=model, initial_matrix=fit.prr_receiver_by_transmitter[-1],
        reserved_oldest=2, budget=4, samples=4, seed=73,
    )

    left = build_route_coverage_trace(evaluate, **arguments)
    right = build_route_coverage_trace(changed, **arguments)
    assert left.selected_columns == right.selected_columns
    assert left.admission_eligible


def test_sequential_analog_uses_measured_columns_but_not_unmeasured_truth() -> None:
    fit = replace(_trace(20, 0), phases=("fit",) * 20)
    evaluate = _phase(_trace(20, 3), 20, "mechanism_select")
    arguments = dict(
        fit=fit, initial_matrix=fit.prr_receiver_by_transmitter[-1],
        prior_neighbors=8, posterior_neighbors=3, mode="combined", budget=4,
    )
    first = _analog_rollout(evaluate, **arguments)
    untouched = next(node for node in range(NODE_COUNT) if node not in first.selected_columns[-1])
    poisoned = evaluate.prr_receiver_by_transmitter.copy()
    poisoned[-1, :, untouched] = 1.0 - poisoned[-1, :, untouched]
    poisoned[-1, untouched, untouched] = 1.0
    second = _analog_rollout(replace(evaluate, prr_receiver_by_transmitter=poisoned), **arguments)

    assert first.selected_columns == second.selected_columns
    assert not first.admission_eligible
    assert first.action_sha256 == second.action_sha256


def test_small_bounded_rework_matrix_preserves_ranges_and_work() -> None:
    config = load_rework_config(CONFIG)
    config["bounded_rework"]["low_rank"]["ranks"] = [2, 4]
    config["bounded_rework"]["low_rank"]["observation_noise_multipliers"] = [1.0]
    config["bounded_rework"]["route_coverage"]["reserved_oldest_columns"] = [0, 2]
    config["bounded_rework"]["route_coverage"]["antithetic_samples"] = 4
    config["bounded_rework"]["sequential_analog"]["prior_neighbor_candidates"] = [4, 8]
    config["bounded_rework"]["sequential_analog"]["posterior_neighbor_candidates"] = [1, 3]
    config["bounded_rework"]["paired_block_bootstrap_replicates"] = 40
    result = run_bounded_rework_experiment(_trace(24, 5), config)

    assert result["source"]["later_ranges_opened"] is False
    assert result["source"]["fit_steps"] == 24
    assert result["source"]["mechanism_select_steps"] == 5
    assert {row["summary"]["selected_probe_columns"] for row in result["rows"]} == {20}
    assert result["boundaries"]["all_hyperparameters_fit_only"] is True
    assert result["decision"]["status"] in {
        "OPEN_DEVELOPMENT_REPLICATION",
        "DESIGN_AND_ACCOUNT_SEQUENTIAL_PROTOCOL",
        "CLOSE_CHIRPBOX_K4_CURRENT_MATRIX_REWORK_AND_PIVOT",
    }


def test_calibration_and_config_mutations_fail_closed(tmp_path: Path) -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["bounded_rework"]["minimum_gain"] = 0.14
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="bounded-rework contract changed"):
        load_rework_config(changed)

    fit = replace(_trace(8, 0), phases=("fit",) * 8)
    with pytest.raises(ValueError, match="residual support"):
        fit_low_rank_decoder(
            fit, budget=4, train_fraction=0.7, ranks=(8,), noise_multipliers=(1.0,),
        )
    with pytest.raises(ValueError, match="neighborhood"):
        fit_sequential_analog(
            fit, budget=4, train_fraction=0.7,
            prior_candidates=(12,), posterior_candidates=(1,),
        )


def test_runner_default_is_source_and_write_free(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("chirpbox_rework_runner", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.main([]) == 0
    assert __import__("json").loads(capsys.readouterr().out) == {
        "hardware": False,
        "later_ranges_opened": False,
        "ready": True,
        "scientific_run": False,
        "source_opened": False,
        "training": False,
        "writes_output": False,
    }


def test_rework_files_remain_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/chirpbox_active_rework.py",
        ROOT / "src/autorole/data/chirpbox_active_rework_experiment.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
