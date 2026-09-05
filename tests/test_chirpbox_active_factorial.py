from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from autorole.data.chirpbox import ChirpBoxTrace, NODE_COUNT
from autorole.data.chirpbox_active_factorial import (
    ActiveActionTrace,
    _fast_route_regret,
    build_action_trace,
    decode_action_trace,
    factorial_identity,
    fit_age_exponent,
    fit_spatial_decoder,
)
from autorole.data.chirpbox_active_monitoring import _route_regret, fit_link_dynamics


def _trace(steps: int, phase: str, *, future_shift: float = 0.0) -> ChirpBoxTrace:
    matrices = np.empty((steps, NODE_COUNT, NODE_COUNT), dtype=np.float64)
    temperatures = np.empty((steps, NODE_COUNT), dtype=np.float64)
    for step in range(steps):
        node = np.arange(NODE_COUNT)
        source = 0.45 + 0.16 * np.sin(0.27 * step + 0.31 * node)
        matrix = np.tile(source[None, :], (NODE_COUNT, 1))
        matrix += 0.09 * np.cos(0.19 * step + 0.23 * node[:, None])
        if step == steps - 1:
            matrix[:, 8] += future_shift
        matrix[:, 4] += 0.12 * np.sin(0.93 * step)
        matrix[:, 15] += 0.09 * np.cos(0.81 * step)
        matrices[step] = np.clip(matrix, 0.0, 1.0)
        np.fill_diagonal(matrices[step], 1.0)
        temperatures[step] = 19.0 + 0.2 * step + 0.1 * node
    return ChirpBoxTrace(
        timestamps_utc=np.arange(steps, dtype=np.int64) * 7200 + 1_620_000_000,
        local_times=tuple(f"2021-05-{step + 1:02d} 00:00:00" for step in range(steps)),
        phases=(phase,) * steps,
        temperatures_c=temperatures,
        prr_receiver_by_transmitter=matrices,
        metadata={"fixture": True},
    )


def test_fixed_action_trace_is_identical_across_decoders_and_work() -> None:
    fit = _trace(16, "fit")
    evaluate = _trace(7, "mechanism_select", future_shift=0.2)
    selector_model = fit_link_dynamics(fit, decoder="hold")
    decoder_model = fit_link_dynamics(fit, decoder="ar1")
    action = build_action_trace(
        evaluate,
        selector_model,
        selector="innovation_sqrt_age",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )
    runs = tuple(
        decode_action_trace(
            evaluate,
            decoder_model,
            action,
            decoder=decoder,
            initial_matrix=fit.prr_receiver_by_transmitter[-1],
        )
        for decoder in ("hold", "ar1")
    )

    assert runs[0].action_sha256 == runs[1].action_sha256 == action.action_sha256
    for field in ("steps", "selected_probe_columns", "probe_packet_transmissions", "receiver_windows"):
        assert runs[0].summary[field] == runs[1].summary[field]
    assert runs[0].summary["selected_probe_columns"] == 28
    assert factorial_identity(runs) == factorial_identity(runs)


@pytest.mark.parametrize("selector", ("innovation_sqrt_age", "route_voi"))
def test_legal_action_cannot_see_current_or_future_matrix(selector: str) -> None:
    fit = _trace(14, "fit")
    original = _trace(5, "mechanism_select")
    changed = _trace(5, "mechanism_select", future_shift=0.45)
    model = fit_link_dynamics(fit, decoder="ar1" if selector == "route_voi" else "hold")
    arguments = dict(
        dynamics=model,
        selector=selector,
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
        selection_decoder="ar1" if selector == "route_voi" else "hold",
        route_samples=4,
    )
    left = build_action_trace(original, **arguments)
    right = build_action_trace(changed, **arguments)

    assert left.selected_columns[:-1] == right.selected_columns[:-1]
    assert left.admission_eligible and right.admission_eligible


def test_oracle_is_current_truth_dependent_and_ineligible() -> None:
    fit = _trace(14, "fit")
    original = _trace(1, "mechanism_select")
    matrices = original.prr_receiver_by_transmitter.copy()
    matrices[0, :, 20] = 0.0
    matrices[0, 20, 20] = 1.0
    changed = replace(original, prr_receiver_by_transmitter=matrices)
    model = fit_link_dynamics(fit, decoder="hold")
    left = build_action_trace(
        original, model, selector="oracle_mse",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )
    right = build_action_trace(
        changed, model, selector="oracle_mse",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )

    assert left.selected_columns != right.selected_columns
    assert not left.admission_eligible and not right.admission_eligible


def test_fast_route_regret_matches_audited_scalar_metric() -> None:
    generator = np.random.default_rng(41)
    truth = generator.random((NODE_COUNT, NODE_COUNT))
    prediction = generator.random((NODE_COUNT, NODE_COUNT))
    np.fill_diagonal(truth, 1.0)
    np.fill_diagonal(prediction, 1.0)

    assert _fast_route_regret(truth, prediction) == pytest.approx(
        _route_regret(truth, prediction), abs=1.0e-15
    )


def test_fit_only_calibrations_return_declared_candidates() -> None:
    fit = _trace(20, "fit")
    age = fit_age_exponent(fit, candidates=(0.0, 0.5, 1.0))
    spatial = fit_spatial_decoder(fit, shrinkages=(0.5, 1.0))

    assert age.selected in age.candidates
    assert age.train_steps + age.validation_steps == fit.steps
    assert set(age.validation_mse) == {"0", "0.5", "1"}
    assert spatial.shrinkage in spatial.candidates
    assert set(spatial.validation_mse) == {"0.5", "1"}

    action = build_action_trace(
        _trace(3, "mechanism_select"),
        fit_link_dynamics(fit, decoder="hold"),
        selector="cyclic",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )
    run = decode_action_trace(
        _trace(3, "mechanism_select"), spatial.dynamics, action,
        decoder="spatial_ar", initial_matrix=fit.prr_receiver_by_transmitter[-1],
        spatial=spatial,
    )
    assert np.all(np.isfinite(run.mse_by_step))


def test_trace_digest_and_calibration_identity_fail_closed() -> None:
    fit = _trace(18, "fit")
    evaluate = _trace(3, "mechanism_select")
    model = fit_link_dynamics(fit, decoder="hold")
    action = build_action_trace(
        evaluate, model, selector="cyclic",
        initial_matrix=fit.prr_receiver_by_transmitter[-1],
    )
    with pytest.raises(ValueError, match="digest"):
        ActiveActionTrace(
            action.selector, action.selected_columns, "0" * 64, action.budget,
            action.selection_decoder, action.admission_eligible, action.parameters,
        )

    spatial = fit_spatial_decoder(fit, shrinkages=(1.0,))
    with pytest.raises(ValueError, match="identity"):
        decode_action_trace(
            evaluate, fit_link_dynamics(fit, decoder="ar1"), action,
            decoder="spatial_ar", initial_matrix=fit.prr_receiver_by_transmitter[-1],
            spatial=spatial,
        )


def test_new_factorial_files_remain_below_review_limit() -> None:
    for path in (Path("src/autorole/data/chirpbox_active_factorial.py"), Path(__file__)):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
