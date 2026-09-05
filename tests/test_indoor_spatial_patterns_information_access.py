from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_active_roles import (
    ActiveRoleSpec,
    fit_active_role_model,
)
from autorole.data.indoor_spatial_patterns_information_access import (
    ACCESS_MODES,
    PRIORITY_FORMULAS,
    build_information_access_trace,
    decode_information_access_trace,
    fit_priority_formulas,
)
from autorole.data.indoor_spatial_patterns_reporting import fit_field_model


def _fixture():
    step = np.arange(520, dtype=np.float64)[:, None]
    node = np.arange(13, dtype=np.float64)[None, :]
    values = (
        22.0
        + 0.7 * np.sin(step / 13.0)
        + 0.12 * np.cos(step / (4.0 + node / 6.0) + node)
        + 0.02 * node
    )
    field = fit_field_model(values[:240])
    spec = ActiveRoleSpec(13, 8, 12)
    model = fit_active_role_model(values[:240], field, spec)
    formulas = fit_priority_formulas(values[:240], model)
    return values[300:], model, spec, formulas


def test_formula_fit_is_finite_fit_only_and_complete() -> None:
    values, model, _, formulas = _fixture()
    assert tuple(formulas) == PRIORITY_FORMULAS
    assert all(row.weights.shape == (13,) for row in formulas.values())
    assert np.all(formulas["uniform"].weights == 1.0)
    assert np.allclose(
        formulas["sqrt_gain"].weights,
        np.sqrt(formulas["gain_norm"].weights),
    )
    changed = values.copy()
    changed[:] = 1.0e6
    assert formulas["uniform"].codec.upper_scale < 10.0
    assert model.field.node_count == 13


@pytest.mark.parametrize("access_mode", ACCESS_MODES)
def test_every_access_mode_is_deterministic_and_accounted(access_mode: str) -> None:
    values, model, spec, formulas = _fixture()
    first = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="current",
        access_mode=access_mode,
        semantic_prefix=("fixture", "five_minute"),
    )
    second = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="current",
        access_mode=access_mode,
        semantic_prefix=("fixture", "five_minute"),
    )
    np.testing.assert_array_equal(first.actions, second.actions)
    assert first.trace_sha256 == second.trace_sha256
    assert first.access_work == second.access_work
    assert np.all(first.active[1:].sum(axis=1) == 8)
    if access_mode == "ideal_order":
        assert not any(first.access_work.values())
    else:
        assert first.access_work["delivered_frames"] == int(first.actions[1:].sum())
        assert first.access_work["control_tx_frames"] > 0


def test_current_policy_reads_only_own_active_values() -> None:
    values, model, spec, formulas = _fixture()
    trace = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="current",
        access_mode="bucketed_hash_w4",
        semantic_prefix=("fixture", "current"),
    )
    poisoned = values.copy()
    poisoned[1:][~trace.active[1:]] = np.nan
    repeated = build_information_access_trace(
        poisoned,
        model,
        spec,
        formulas["uniform"],
        information_cut="current",
        access_mode="bucketed_hash_w4",
        semantic_prefix=("fixture", "current"),
    )
    np.testing.assert_array_equal(repeated.actions, trace.actions)


def test_lagged_cut_cannot_use_same_step_value() -> None:
    values, model, spec, formulas = _fixture()
    trace = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="lagged",
        access_mode="timer4_grants",
        semantic_prefix=("fixture", "lagged"),
    )
    step = 7
    changed = values.copy()
    changed[step, np.flatnonzero(trace.active[step])[0]] += 50.0
    repeated = build_information_access_trace(
        changed,
        model,
        spec,
        formulas["uniform"],
        information_cut="lagged",
        access_mode="timer4_grants",
        semantic_prefix=("fixture", "lagged"),
    )
    np.testing.assert_array_equal(repeated.actions[: step + 1], trace.actions[: step + 1])


def test_decoder_keeps_fixed_denominator_and_separates_full_from_diagonal() -> None:
    values, model, spec, formulas = _fixture()
    trace = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="current",
        access_mode="bucketed_hash_w2",
        semantic_prefix=("fixture", "decode"),
    )
    full = decode_information_access_trace(
        values, model, spec, trace, decoder="full", block_steps=24
    )
    diagonal = decode_information_access_trace(
        values, model, spec, trace, decoder="diagonal", block_steps=24
    )
    assert full.summary["post_n"] == diagonal.summary["post_n"] == 219 * 13
    assert full.summary["trace_sha256"] == diagonal.summary["trace_sha256"]
    assert not np.allclose(full.post_squared_error, diagonal.post_squared_error)
    assert np.all(full.post_squared_error[trace.actions[1:]] == 0)


def test_trace_rejects_work_or_action_tampering() -> None:
    values, model, spec, formulas = _fixture()
    trace = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="current",
        access_mode="timer4_single_close",
        semantic_prefix=("fixture", "tamper"),
    )
    work = dict(trace.access_work)
    work["data_tx_bytes"] += 1
    with pytest.raises(ValueError, match="digest"):
        replace(trace, access_work=work)
    actions = trace.actions.copy()
    actions[2, 0] = ~actions[2, 0]
    with pytest.raises(ValueError, match="digest"):
        replace(trace, actions=actions)
