from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_censored_belief import (
    CensoredBeliefModel,
    fit_conditional_mean_model,
    make_expiry_model,
    run_censored_belief_protocol,
)
from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_censored_fit import (
    _fit_codes,
    _summarize_candidate,
    validate_censored_fit_config,
)
from autorole.data.spatial_event_triggered_protocol import run_event_triggered_pair


ROOT = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml").read_text())
TRANSPORT = BASE["transport"]
NO_LOSS = TRANSPORT["profiles"]["no_loss"]
FIT_CONFIG_PATH = ROOT / "configs/tasks/spatial_event_censored_belief_fit_diagnostic.yaml"
FIT_CONFIG = yaml.safe_load(FIT_CONFIG_PATH.read_text())


def _tree():
    coords = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.2], [3.0, 0.0]])
    return coords, build_geometry_tree(coords, neighbors=2, maximum_hops=3)


def _expiry() -> CensoredBeliefModel:
    return make_expiry_model(trigger_code=51, delta_code=64, maximum_silence_steps=8)


def test_deterministic_expiry_uses_only_last_transmission_and_public_silence_age() -> None:
    model = _expiry()
    assert model.estimate_silence(90, 1) == 90
    assert model.estimate_silence(90, 7) == 90
    assert model.estimate_silence(90, 8) == 0
    assert model.estimate_silence(255, 0) == 0
    assert model.estimate_silence(90, 80) == 0


def test_conditional_mean_is_fit_only_deterministic_and_falls_back_without_support() -> None:
    rows = np.zeros((12, 3), dtype=np.uint8)
    rows[0, 0] = 80
    rows[1:8, 0] = np.asarray([79, 78, 77, 76, 75, 74, 73], dtype=np.uint8)
    first = fit_conditional_mean_model(
        (rows,), trigger_code=51, delta_code=64, maximum_silence_steps=8
    )
    second = fit_conditional_mean_model(
        (rows.copy(),), trigger_code=51, delta_code=64, maximum_silence_steps=8
    )
    assert first == second
    assert first.model_sha256 == second.model_sha256
    assert first.estimate_silence(80, 1) == 79
    assert first.estimate_silence(80, 7) == 73
    assert first.estimate_silence(91, 8) == 0
    assert first.summary()["fit_silent_observations"] == 32


def test_model_rejects_mutable_or_malformed_fit_tables() -> None:
    model = fit_conditional_mean_model(
        (np.zeros((3, 2), dtype=np.uint8),),
        trigger_code=51,
        delta_code=64,
        maximum_silence_steps=8,
    )
    assert isinstance(model.conditional_means, tuple)
    with pytest.raises(ValueError, match="table shape"):
        replace(model, conditional_means=((0,),))
    changed = list(model.conditional_means or ())
    changed[0] = tuple([1, *changed[0][1:]])
    with pytest.raises(ValueError, match="hash does not bind"):
        replace(model, conditional_means=tuple(changed))
    with pytest.raises(ValueError, match="hash does not bind"):
        replace(model, model_sha256="0" * 64)


def test_future_codes_cannot_change_an_already_issued_reporter_set() -> None:
    coords, tree = _tree()
    static = tuple(node for node in range(tree.node_count) if node != tree.root)[:1]
    codes = np.zeros((6, tree.node_count), dtype=np.uint8)
    codes[0, 0] = 90
    future = codes.copy()
    future[1:, :] = 100
    kwargs = dict(
        tree=tree,
        coords=coords,
        model=_expiry(),
        k=1,
        static=static,
        transport_config=TRANSPORT,
        loss_config=NO_LOSS,
        seed=31,
    )
    first = run_censored_belief_protocol(codes, **kwargs)
    changed = run_censored_belief_protocol(future, **kwargs)
    assert first.requested_actions[0] == changed.requested_actions[0]
    assert first.requested_actions[1:] != changed.requested_actions[1:]


def test_known_silence_charges_every_reserved_end_to_end_receive_slot() -> None:
    coords, tree = _tree()
    static = tuple(node for node in range(tree.node_count) if node != tree.root)[:1]
    codes = np.zeros((7, tree.node_count), dtype=np.uint8)
    result = run_censored_belief_protocol(
        codes,
        tree,
        coords,
        _expiry(),
        k=1,
        static=static,
        transport_config=TRANSPORT,
        loss_config=NO_LOSS,
        seed=37,
    )
    path_hops = sum(tree.depth)
    expected_windows = (len(codes) - 1) * path_hops
    assert result.scheduled_silence_receive_windows == expected_windows
    assert result.work["totals"]["scheduled_receive_window_us"] == (
        expected_windows * TRANSPORT["scheduled_receive_window_us"]
    )
    assert result.local_trigger_events == 0
    assert result.local_update_deliveries == 0


def test_change_only_assignment_is_action_exact_and_suppresses_stable_announcements() -> None:
    coords, tree = _tree()
    static = tuple(node for node in range(tree.node_count) if node != tree.root)[:1]
    codes = np.zeros((7, tree.node_count), dtype=np.uint8)
    result = run_censored_belief_protocol(
        codes,
        tree,
        coords,
        _expiry(),
        k=1,
        static=static,
        transport_config=TRANSPORT,
        loss_config=NO_LOSS,
        seed=41,
    )
    assert result.reporter_set_changes == 0
    assert result.suppressed_unchanged_assignments == len(codes) - 1
    assert result.assignment_work["totals"]["tx_frame_bytes"] == 0
    assert result.always_announce_assignment_work["totals"]["tx_frame_bytes"] > 0
    assert result.requested_actions == result.realized_actions


def test_candidate_reuses_the_exact_parent_trigger_rule() -> None:
    coords, tree = _tree()
    static = tuple(node for node in range(tree.node_count) if node != tree.root)[:1]
    codes = np.zeros((12, tree.node_count), dtype=np.uint8)
    codes[0, 0], codes[1:9, 0], codes[9, 0] = 90, 88, 90
    candidate = run_censored_belief_protocol(
        codes,
        tree,
        coords,
        _expiry(),
        k=1,
        static=static,
        transport_config=TRANSPORT,
        loss_config=NO_LOSS,
        seed=43,
    )
    parent = run_event_triggered_pair(
        codes,
        tree,
        coords,
        k=1,
        static=static,
        trigger_code=51,
        delta_code=64,
        maximum_silence_steps=8,
        cache_ttl_steps=8,
        transport_config=TRANSPORT,
        loss_config=NO_LOSS,
        seed=43,
    )
    assert candidate.local_trigger_events == parent.persistent.local_trigger_events
    assert candidate.local_update_deliveries == parent.persistent.local_update_deliveries
    assert candidate.uplink_work["totals"]["tx_frame_bytes"] == (
        parent.persistent.uplink_work["totals"]["tx_frame_bytes"]
    )


def test_lossy_profile_is_rejected_before_silence_can_be_misread() -> None:
    coords, tree = _tree()
    lossy = dict(NO_LOSS)
    lossy["good_drop_probability"] = 0.01
    with pytest.raises(ValueError, match="unambiguous"):
        run_censored_belief_protocol(
            np.zeros((3, tree.node_count), dtype=np.uint8),
            tree,
            coords,
            _expiry(),
            k=1,
            static=(0,),
            transport_config=TRANSPORT,
            loss_config=lossy,
            seed=47,
        )


def test_fit_contract_rejects_information_or_parent_drift() -> None:
    parsed = validate_censored_fit_config(FIT_CONFIG)
    assert parsed["fit"]["expected_cases"] == 72
    changed = yaml.safe_load(FIT_CONFIG_PATH.read_text())
    changed["information_cut"]["forbidden"].remove("native_validation_value")
    with pytest.raises(ValueError, match="information cut"):
        validate_censored_fit_config(changed)
    changed = yaml.safe_load(FIT_CONFIG_PATH.read_text())
    changed["parents"]["trigger_result"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="parent result"):
        validate_censored_fit_config(changed)


def test_fit_code_projection_is_invariant_to_native_validation_values() -> None:
    source = SimpleNamespace(
        resampled_background=np.asarray([[0.0, 2.5], [3.0, -1.0], [1.0, 4.0]]),
        native_background=np.asarray([[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]]),
        availability=np.asarray([[True, True], [True, False], [True, True]]),
    )
    plan = SimpleNamespace(signal=np.asarray([[0.0, 0.5], [1.0, 2.0], [3.0, 0.0]]))
    first = _fit_codes(source, plan, np.asarray([0, 1]))
    source.native_background[:] = -999.0
    second = _fit_codes(source, plan, np.asarray([0, 1]))
    np.testing.assert_array_equal(first, second)
    assert first[1, 1] == 255


def test_fit_gate_requires_task_opportunity_retention_and_bounded_churn() -> None:
    rows = []
    for phase in range(8):
        for seed in (202609201, 202609211, 202609219):
            for density, budget, _ in (
                ("native_full", "fixed_k_4", 4),
                ("native_full", "fixed_fraction_20pct", 8),
                ("geometry_farthest_half", "fixed_k_4", 4),
            ):
                rows.append({
                    "candidate": "deterministic_expiry",
                    "phase_offset": phase,
                    "event_seed": seed,
                    "density": density,
                    "budget_id": budget,
                    "task_gain": 0.20,
                    "direct_opportunity": 0.24,
                    "direct_gain_retained": 0.84,
                    "reporter_set_change_rate": 0.20,
                    "candidate_loss": 0.4,
                    "frame_bytes": 100.0,
                    "scheduled_receive_window_us": 1000.0,
                })
    passed = _summarize_candidate("deterministic_expiry", rows, FIT_CONFIG["gate"])
    assert passed["passed"] is True and passed["passing_phases"] == 8
    poisoned = [dict(row) for row in rows]
    for row in poisoned:
        if row["phase_offset"] < 2:
            row["reporter_set_change_rate"] = 0.9
    failed = _summarize_candidate("deterministic_expiry", poisoned, FIT_CONFIG["gate"])
    assert failed["passed"] is False and failed["passing_phases"] == 6


def test_fit_runner_dry_run_is_nonexecuting() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_censored_belief_fit.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = yaml.safe_load(completed.stdout)
    assert payload["ready"] is True
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["native_validation_values_used"] is False
    assert payload["test_partition_used"] is False
