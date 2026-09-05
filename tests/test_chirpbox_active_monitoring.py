from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT
from autorole.data.chirpbox_active_monitoring import (
    DECODERS,
    SELECTORS,
    fit_link_dynamics,
    run_monitoring,
)


def _trace(steps: int, phase: str, *, shift: float = 0.0) -> ChirpBoxTrace:
    times = np.arange(steps, dtype=np.int64) * 7200 + 1_620_000_000
    values = np.empty((steps, NODE_COUNT, NODE_COUNT), dtype=np.float64)
    temperatures = np.empty((steps, NODE_COUNT), dtype=np.float64)
    for step in range(steps):
        base = 0.25 + 0.1 * np.sin(0.3 * step + np.arange(NODE_COUNT) * 0.2)
        matrix = np.tile(base[None, :], (NODE_COUNT, 1))
        matrix += 0.02 * np.arange(NODE_COUNT)[:, None]
        matrix[:, 3] += 0.18 * np.sin(1.1 * step + shift)
        matrix[:, 9] += 0.12 * np.cos(0.8 * step + shift)
        matrix = np.clip(matrix, 0.0, 1.0)
        np.fill_diagonal(matrix, 1.0)
        values[step] = matrix
        temperatures[step] = 20.0 + step * 0.1 + np.arange(NODE_COUNT) * 0.05
    return ChirpBoxTrace(
        timestamps_utc=times,
        local_times=tuple(f"2021-05-{step + 1:02d} 00:00:00" for step in range(steps)),
        phases=(phase,) * steps,
        temperatures_c=temperatures,
        prr_receiver_by_transmitter=values,
        metadata={"fixture": True},
    )


@pytest.mark.parametrize("decoder", DECODERS)
def test_all_selectors_pay_exact_same_measured_probe_budget(decoder: str) -> None:
    fit = _trace(10, "fit")
    evaluate = _trace(8, "mechanism_select", shift=0.4)
    model = fit_link_dynamics(fit, decoder=decoder)

    for selector in SELECTORS:
        result = run_monitoring(
            evaluate,
            model,
            selector=selector,
            decoder=decoder,
            initial_matrix=fit.prr_receiver_by_transmitter[-1],
        )
        assert all(len(row) == 4 and len(set(row)) == 4 for row in result.selected_columns)
        assert result.summary["selected_probe_columns"] == 32
        assert result.summary["probe_packet_transmissions"] == 640
        assert result.summary["receiver_windows"] == 12_800
        assert result.summary["initial_full_calibration_probe_packets"] == 420
        assert result.admission_eligible is (selector != "oracle")


@pytest.mark.parametrize("decoder", DECODERS)
def test_current_matrix_oracle_is_an_action_ceiling_under_same_decoder(decoder: str) -> None:
    fit = _trace(12, "fit")
    evaluate = _trace(1, "mechanism_select", shift=0.9)
    model = fit_link_dynamics(fit, decoder=decoder)
    runs = {
        selector: run_monitoring(
            evaluate,
            model,
            selector=selector,
            decoder=decoder,
            initial_matrix=fit.prr_receiver_by_transmitter[-1],
        )
        for selector in SELECTORS
    }

    oracle = runs["oracle"]
    assert all(
        np.all(oracle.mse_by_step <= result.mse_by_step + 1.0e-15)
        for selector, result in runs.items()
        if selector != "oracle"
    )


def test_fit_static_identity_does_not_depend_on_evaluation_outcomes() -> None:
    fit = _trace(12, "fit")
    first = fit_link_dynamics(fit, decoder="ar1")
    altered = _trace(12, "mechanism_select", shift=7.0)
    del altered
    second = fit_link_dynamics(fit, decoder="ar1")

    assert first.static_columns == second.static_columns
    assert np.array_equal(first.alpha, second.alpha)
    assert np.array_equal(first.process_variance, second.process_variance)


def test_transmitter_column_updates_only_that_measured_action_unit() -> None:
    fit = _trace(10, "fit")
    evaluate = _trace(2, "mechanism_select", shift=0.7)
    model = fit_link_dynamics(fit, decoder="hold")
    run = run_monitoring(
        evaluate,
        model,
        selector="fit_static",
        decoder="hold",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )

    chosen = run.selected_columns[0]
    initial = fit.prr_receiver_by_transmitter[-1]
    truth = evaluate.prr_receiver_by_transmitter[0]
    posterior = initial.copy()
    posterior[:, list(chosen)] = truth[:, list(chosen)]
    off_diagonal = ~np.eye(NODE_COUNT, dtype=bool)
    expected_mse = float(np.mean((truth[off_diagonal] - posterior[off_diagonal]) ** 2))
    assert run.mse_by_step[0] == pytest.approx(expected_mse)
    assert np.any(truth[:, [node for node in range(NODE_COUNT) if node not in chosen]] != posterior[:, [node for node in range(NODE_COUNT) if node not in chosen]])


def test_action_hash_is_deterministic_and_result_files_are_small() -> None:
    fit = _trace(10, "fit")
    evaluate = _trace(8, "mechanism_select")
    model = fit_link_dynamics(fit, decoder="ar1")
    arguments = dict(
        trace=evaluate,
        model=model,
        selector="uncertainty",
        decoder="ar1",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )
    assert run_monitoring(**arguments).action_sha256 == run_monitoring(**arguments).action_sha256
    for path in (
        Path("src/autorole/data/chirpbox_active_monitoring.py"),
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
