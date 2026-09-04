from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autorole.data.intel_directed_link import build_directed_data_tree, parse_selected_prr_matrix
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model, greedy_covariance_nodes
from autorole.data.intel_event_rate_control import (
    build_token_bucket_event_trace,
    validation_logical_transmit_hotspot,
)


def _fitted(steps: int = 900, nodes: int = 4):
    rng = np.random.default_rng(41)
    time = np.arange(steps, dtype=np.float64)[:, None]
    values = 20.0 + np.sin(time / 9.0) * np.linspace(0.8, 1.2, nodes)[None, :]
    values += rng.normal(0.0, 0.15, size=values.shape)
    observed = np.ones_like(values, dtype=bool)
    model = fit_intel_event_model(values, observed, range(300), transform="identity")
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(normalized, observed, range(300, 500), model)
    static = greedy_covariance_nodes(
        model.initial_covariance, model.measurement_variance, range(nodes), nodes
    )
    return values, observed, model, normalized, calibration, static


def _tree():
    frame = pd.DataFrame(
        (
            (1, 2, 0.9), (2, 1, 0.9),
            (2, 4, 0.9), (4, 2, 0.9),
            (3, 4, 0.9), (4, 3, 0.9),
        ),
        columns=("src", "dst", "prob"),
    )
    matrix = parse_selected_prr_matrix(frame, (1, 2, 3, 4))
    return build_directed_data_tree(matrix, root=4, min_prr=0.5, max_hops=2)


def test_empty_limited_roster_is_exact_event_r20_parity() -> None:
    _, observed, model, normalized, calibration, static = _fitted()
    ordinary = build_action_trace(
        normalized, observed, range(500, 850), model, calibration, static, "event_r20"
    )
    controlled = build_token_bucket_event_trace(
        normalized, observed, range(500, 850), model, calibration,
        limited_source_indices=(), token_capacity=2,
    )
    assert controlled.trace == ordinary
    assert controlled.suppressed_trigger_opportunities == 0


def test_token_bucket_is_local_causal_and_bounds_each_limited_source() -> None:
    _, observed, model, normalized, calibration, _ = _fitted()
    controlled = build_token_bucket_event_trace(
        normalized, observed, range(500, 850), model, calibration,
        limited_source_indices=(0, 1), token_rate_per_step=0.20, token_capacity=1,
    )
    selected = [step.selected for step in controlled.trace.steps]
    for node in (0, 1):
        ordinals = [index for index, nodes in enumerate(selected) if node in nodes]
        assert all(right - left >= 5 for left, right in zip(ordinals[1:], ordinals[2:]))
    assert controlled.suppressed_trigger_opportunities > 0
    changed = normalized.copy()
    changed[849] += 100.0
    changed_trace = build_token_bucket_event_trace(
        changed, observed, range(500, 850), model, calibration,
        limited_source_indices=(0, 1), token_rate_per_step=0.20, token_capacity=1,
    )
    assert changed_trace.trace.action_sha256 == controlled.trace.action_sha256


def test_validation_hotspot_selects_sources_on_busiest_transmit_subtree() -> None:
    _, observed, model, normalized, calibration, static = _fitted()
    trace = build_action_trace(
        normalized, observed, range(500, 850), model, calibration, static, "event_r20"
    )
    hotspot = validation_logical_transmit_hotspot(trace, _tree(), ("1", "2", "3", "4"))
    assert hotspot.node_id == "2"
    assert hotspot.limited_source_indices == (0, 1)
    assert hotspot.logical_transmit_opportunities > 0


def test_invalid_rate_control_inputs_fail_closed() -> None:
    _, observed, model, normalized, calibration, _ = _fitted()
    with pytest.raises(ValueError, match="token-bucket"):
        build_token_bucket_event_trace(
            normalized, observed, range(500, 850), model, calibration,
            limited_source_indices=(0,), token_rate_per_step=0.0,
        )
    with pytest.raises(ValueError, match="hotspot"):
        validation_logical_transmit_hotspot(
            build_token_bucket_event_trace(
                normalized, observed, range(500, 850), model, calibration,
                limited_source_indices=(),
            ).trace,
            _tree(),
            ("1", "2", "3"),
        )
