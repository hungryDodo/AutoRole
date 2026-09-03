from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_temporal_evidence import (
    MODEL_DEFINITIONS,
    fit_temporal_evidence_models,
    run_temporal_transition_protocol,
    temporal_evidence_codes,
    temporal_teacher_actions,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml").read_text())
TRANSPORT = BASE["transport"]
NO_LOSS = TRANSPORT["profiles"]["no_loss"]


def _background(rows: int = 80, nodes: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    values = rng.normal(0.0, 1.0, size=(rows, nodes))
    available = np.ones_like(values, dtype=bool)
    available[9:12, 2] = False
    values[~available] = 0.0
    return values, available


def test_parallel_model_roster_is_fit_deterministic_and_content_bound() -> None:
    background, available = _background()
    first = fit_temporal_evidence_models(background, available)
    second = fit_temporal_evidence_models(background.copy(), available.copy())
    assert first == second
    assert [model.name for model in first] == [row["name"] for row in MODEL_DEFINITIONS]
    assert len({model.model_sha256 for model in first}) == 6
    with pytest.raises(ValueError, match="hash does not bind"):
        replace(first[0], calibration_scale=tuple(value + 0.1 for value in first[0].calibration_scale))
    with pytest.raises(ValueError, match="frozen schema"):
        replace(first[1], window_steps=7)


def test_each_temporal_mechanism_is_causal_under_future_poison() -> None:
    background, available = _background()
    observations = background.copy()
    observations[10:20, 0] += 4.0
    poisoned = observations.copy()
    poisoned[31:] = -9.0
    for model in fit_temporal_evidence_models(background, available):
        original = temporal_evidence_codes(observations, available, model)
        changed = temporal_evidence_codes(poisoned, available, model)
        np.testing.assert_array_equal(original[:31], changed[:31])
        assert np.any(original[31:] != changed[31:])
        assert np.all(original[~available] == 255)


def test_temporal_statistics_raise_sustained_evidence_without_using_future() -> None:
    background, available = _background()
    observations = background.copy()
    observations[20:32, 1] += 5.0
    for model in fit_temporal_evidence_models(background, available):
        codes = temporal_evidence_codes(observations, available, model)
        assert float(np.mean(codes[25:32, 1])) > float(np.mean(codes[:15, 1]))


def test_four_step_responsibility_dwell_bounds_set_change_incidence() -> None:
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    codes = np.zeros((41, 4), dtype=np.uint8)
    for step in range(40):
        codes[step, step % 4] = 200
    fast = temporal_teacher_actions(
        codes, coords, k=1, static=(0,), trigger_code=51, minimum_dwell_steps=1
    )
    held = temporal_teacher_actions(
        codes, coords, k=1, static=(0,), trigger_code=51, minimum_dwell_steps=4
    )
    assert fast.reporter_set_change_rate > 0.70
    assert fast.reporter_set_change_rate > 2.0 * held.reporter_set_change_rate
    assert held.reporter_set_change_rate <= 0.25
    assert held.reporter_set_changes <= 10
    assert held.mean_reporter_dwell_steps >= 4.0


def test_teacher_action_prefix_cannot_be_changed_by_future_codes() -> None:
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    codes = np.zeros((15, 3), dtype=np.uint8)
    codes[:7, 0] = 180
    future = codes.copy()
    future[8:, 2] = 240
    kwargs = dict(k=1, static=(1,), trigger_code=51, minimum_dwell_steps=4)
    first = temporal_teacher_actions(codes, coords, **kwargs)
    changed = temporal_teacher_actions(future, coords, **kwargs)
    assert first.actions[:8] == changed.actions[:8]


def test_paid_protocol_reports_both_activation_and_deactivation_and_charges_slots() -> None:
    background, available = _background(nodes=4)
    model = fit_temporal_evidence_models(background, available)[0]
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.2], [3.0, 0.0]])
    tree = build_geometry_tree(coords, neighbors=2, maximum_hops=3)
    source = next(node for node in range(4) if node != tree.root)
    codes = np.zeros((9, 4), dtype=np.uint8)
    codes[1:4, source] = 120
    result = run_temporal_transition_protocol(
        codes, tree, coords, model, k=1, static=(tree.root,), trigger_code=51,
        delta_code=64, maximum_refresh_steps=8, minimum_dwell_steps=4,
        transport_config=TRANSPORT, loss_config=NO_LOSS, seed=23,
    )
    assert result.activation_messages == 1
    assert result.deactivation_messages == 1
    assert result.delta_messages == 0 and result.refresh_messages == 0
    fired_hops = 2 * tree.depth[source]
    potential_windows = (len(codes) - 1) * sum(tree.depth)
    assert result.scheduled_silence_receive_windows == potential_windows - fired_hops
    assert result.potential_slot_listen_us == (
        potential_windows * TRANSPORT["scheduled_receive_window_us"]
    )
    assert result.work["totals"]["tx_frame_bytes"] > 0
    assert result.low_rate_sensing_requests == (len(codes) - 1) * 4


def test_paid_protocol_rejects_ambiguous_loss_before_sending() -> None:
    background, available = _background(nodes=4)
    model = fit_temporal_evidence_models(background, available)[0]
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.2], [3.0, 0.0]])
    tree = build_geometry_tree(coords, neighbors=2, maximum_hops=3)
    lossy = dict(NO_LOSS)
    lossy["good_drop_probability"] = 0.01
    with pytest.raises(ValueError, match="no-loss"):
        run_temporal_transition_protocol(
            np.zeros((3, 4), dtype=np.uint8), tree, coords, model,
            k=1, static=(0,), trigger_code=51, delta_code=64,
            maximum_refresh_steps=8, minimum_dwell_steps=4,
            transport_config=TRANSPORT, loss_config=lossy, seed=29,
        )


def test_explicit_transition_protocol_preserves_causal_action_prefix() -> None:
    background, available = _background(nodes=4)
    model = fit_temporal_evidence_models(background, available)[0]
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.2], [3.0, 0.0]])
    tree = build_geometry_tree(coords, neighbors=2, maximum_hops=3)
    codes = np.zeros((12, 4), dtype=np.uint8)
    codes[:6, 0] = 100
    future = codes.copy()
    future[7:, 3] = 200
    kwargs = dict(
        tree=tree, coords=coords, model=model, k=1, static=(1,), trigger_code=51,
        delta_code=64, maximum_refresh_steps=8, minimum_dwell_steps=4,
        transport_config=TRANSPORT, loss_config=NO_LOSS, seed=31,
    )
    first = run_temporal_transition_protocol(codes, **kwargs)
    changed = run_temporal_transition_protocol(future, **kwargs)
    assert first.actions.actions[:7] == changed.actions.actions[:7]


def test_batched_transition_only_opens_frozen_cadence_slots() -> None:
    background, available = _background(nodes=4)
    model = fit_temporal_evidence_models(background, available)[0]
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.2], [3.0, 0.0]])
    tree = build_geometry_tree(coords, neighbors=2, maximum_hops=3)
    codes = np.zeros((18, 4), dtype=np.uint8)
    codes[2:11, 1] = 180
    result = run_temporal_transition_protocol(
        codes, tree, coords, model, k=1, static=(tree.root,), trigger_code=51,
        delta_code=64, maximum_refresh_steps=8, minimum_dwell_steps=4,
        transport_config=TRANSPORT, loss_config=NO_LOSS, seed=37, cadence=8,
    )
    expected_slots = len(range(0, len(codes) - 1, 8))
    assert result.potential_slot_listen_us == (
        expected_slots * sum(tree.depth) * TRANSPORT["scheduled_receive_window_us"]
    )
    assert result.actions.actions[1:8] == (result.actions.actions[0],) * 7
    assert result.actions.actions[9:16] == (result.actions.actions[8],) * 7
    assert result.low_rate_sensing_realized == int(np.count_nonzero(codes[:-1] != 255))
