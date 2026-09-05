from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pandas as pd
import pytest

from autorole.data.intel_block_feedback import (
    BlockFeedbackPacket,
    bitmap_from_indices,
    expected_block_feedback_combined_bytes,
    keyed_block_feedback_uniform,
    simulate_block_feedback_broadcast,
)
from autorole.data.intel_directed_link import parse_selected_prr_matrix, tree_from_parents
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import MaterialTolerance
from autorole.data.intel_receiver_belief import (
    BeliefAttempt,
    ReceiverHypothesis,
    apply_unobserved_attempt,
    build_receiver_belief_action,
    condition_on_block_delivery,
    expected_delivery_probabilities,
    expected_transport_work_weights,
    fit_receiver_belief_calibration,
    initial_receiver_belief,
    receiver_material_score,
    trace_expected_work,
)
from autorole.data.intel_receiver_belief_hybrid import (
    build_hybrid_receiver_action,
    fit_hybrid_receiver_calibration,
)
from autorole.data.intel_receiver_belief_run import (
    ReceiverBeliefMechanism,
    run_receiver_belief_mechanism,
)


def _model(nodes: int = 5) -> IntelEventModel:
    return IntelEventModel(
        transform="identity",
        transform_mean=0.0,
        transform_scale=1.0,
        alpha=0.9,
        bias=0.0,
        initial_covariance=np.eye(nodes),
        process_covariance=np.eye(nodes) * 0.1,
        measurement_variance=np.ones(nodes) * 0.01,
        local_residual_variance=0.1,
        fit_pairs=100,
        pair_counts_min_median=(100, 100),
    )


def _calibration() -> TriggerCalibration:
    return TriggerCalibration(
        thresholds={0.10: 1.0, 0.16: 1.0, 0.20: 1.0},
        achieved_rates={0.10: 0.10, 0.16: 0.16, 0.20: 0.20},
        fit_available_samples=100,
    )


def _tree(probability: float = 1.0):
    rows = [
        (left, right, probability)
        for left in (1, 2, 3)
        for right in (1, 2, 3)
        if left != right
    ]
    matrix = parse_selected_prr_matrix(
        pd.DataFrame(rows, columns=("src", "dst", "prob")), (1, 2, 3)
    )
    return tree_from_parents(
        matrix, root="3", min_prr=min(probability, 1.0), max_hops=2,
        parent={"1": "2", "2": "3"},
    )


def test_unobserved_attempt_updates_only_a_probability_model() -> None:
    belief = initial_receiver_belief("bounded_mixture", 4)
    first = apply_unobserved_attempt(belief, BeliefAttempt(0, 2.0, 0.25))
    second = apply_unobserved_attempt(first, BeliefAttempt(1, 4.0, 0.50))

    assert [(row.mass, row.generation_ordinal, row.normalized_value) for row in first.hypotheses] == [
        (0.25, 0.0, 2.0), (0.75, -1.0, 0.0)
    ]
    assert [row.mass for row in second.hypotheses] == [0.5, 0.125, 0.375]
    assert [row.generation_ordinal for row in second.hypotheses] == [1.0, 0.0, -1.0]


def test_expected_state_is_a_declared_moment_collapse() -> None:
    belief = apply_unobserved_attempt(
        initial_receiver_belief("expected_state", 4),
        BeliefAttempt(2, 6.0, 0.25),
    )

    assert len(belief.hypotheses) == 1
    assert belief.hypotheses[0].mass == 1.0
    assert belief.hypotheses[0].generation_ordinal == pytest.approx(-0.25)
    assert belief.hypotheses[0].normalized_value == pytest.approx(1.5)


def test_block_bit_conditions_on_any_delivery_without_revealing_which() -> None:
    prior = initial_receiver_belief("bounded_mixture", 4)
    attempts = (BeliefAttempt(0, 2.0, 0.25), BeliefAttempt(1, 4.0, 0.50))

    failed = condition_on_block_delivery(prior, attempts, any_delivered=False)
    delivered = condition_on_block_delivery(prior, attempts, any_delivered=True)

    assert failed is prior
    assert [row.mass for row in delivered.hypotheses] == pytest.approx([0.8, 0.2])
    assert [row.generation_ordinal for row in delivered.hypotheses] == [1.0, 0.0]
    with pytest.raises(ValueError, match="empty block"):
        condition_on_block_delivery(prior, (), any_delivered=True)
    tiny = condition_on_block_delivery(
        prior, (BeliefAttempt(2, 7.0, 1.0e-9),), any_delivered=True
    )
    assert tiny.hypotheses == (ReceiverHypothesis(1.0, 2.0, 7.0),)


def test_material_score_distinguishes_expected_and_mixture_state() -> None:
    model = _model(1)
    mixture = replace(initial_receiver_belief("bounded_mixture", 4), hypotheses=(
        ReceiverHypothesis(0.5, 1.0, -2.0),
        ReceiverHypothesis(0.5, 1.0, 2.0),
    ))
    collapsed = replace(initial_receiver_belief("expected_state", 4), hypotheses=(
        ReceiverHypothesis(1.0, 1.0, 0.0),
    ))

    assert receiver_material_score(
        mixture, current_normalized=0.0, current_ordinal=3,
        model=model, tolerance_c=0.2,
    ) > 0.0
    assert receiver_material_score(
        collapsed, current_normalized=0.0, current_ordinal=3,
        model=model, tolerance_c=0.2,
    ) == 0.0


def test_expected_path_probability_and_work_match_two_hop_arithmetic() -> None:
    tree = _tree(0.5)

    probability = expected_delivery_probabilities(tree, ("1", "2", "3"), max_retries=1)
    work = expected_transport_work_weights(
        tree, ("1", "2", "3"), max_retries=1,
        data_frame_bytes=11, ack_bytes=4,
    )

    assert probability.tolist() == pytest.approx([0.75**2, 0.75, 1.0])
    one_hop = 2.0 * ((2.0 - 0.25) * 11 + (0.5 * (2.0 - 0.25)) * 4)
    assert work.tolist() == pytest.approx([one_hop + 0.75 * one_hop, one_hop, 0.0])


def test_belief_action_is_deterministic_and_fit_respects_both_budgets() -> None:
    steps, nodes = 90, 5
    time = np.arange(steps, dtype=np.float64)
    values = np.column_stack([
        np.sin(time / (7.0 + node)) + node * 0.1 for node in range(nodes)
    ])
    observed = np.ones_like(values, dtype=bool)
    model, calibration = _model(nodes), _calibration()
    tolerance = MaterialTolerance(0.90, 0.1, 100)
    probabilities = np.asarray([0.35, 0.50, 0.65, 0.80, 1.0])
    work = np.asarray([5.0, 4.0, 3.0, 2.0, 0.0])
    indices = range(10, 80)

    fitted = fit_receiver_belief_calibration(
        values, observed, indices, model, calibration, tolerance, (0, 1, 2, 3),
        delivery_probabilities=probabilities, expected_work_weights=work,
        mode="bounded_mixture", maximum_hypotheses=4,
        threshold_grid_quantiles=65, local_sink_index=4,
    )
    action = build_receiver_belief_action(
        values, observed, indices, model, tolerance,
        delivery_probabilities=probabilities, mode="bounded_mixture",
        maximum_hypotheses=4, threshold=fitted.threshold, local_sink_index=4,
    )
    periodic = build_action_trace(
        values, observed, indices, model, calibration, (0, 1, 2, 3),
        "periodic_k4", budget_count=4,
    )

    assert action.action_sha256 == fitted.action_sha256
    assert fitted.achieved_network_reports <= fitted.target_network_reports
    assert trace_expected_work(action, work) <= trace_expected_work(periodic, work)
    assert fitted.fixed_expected_work == 0.0
    assert fitted.achieved_expected_work == fitted.achieved_measurement_expected_work
    assert build_receiver_belief_action(
        values, observed, indices, model, tolerance,
        delivery_probabilities=probabilities, mode="bounded_mixture",
        maximum_hypotheses=4, threshold=fitted.threshold, local_sink_index=4,
    ) == action


def test_expected_receiver_age_floor_prevents_low_magnitude_starvation() -> None:
    steps, nodes = 40, 5
    values = np.zeros((steps, nodes), dtype=np.float64)
    observed = np.ones_like(values, dtype=bool)
    action = build_receiver_belief_action(
        values, observed, range(steps), _model(nodes),
        MaterialTolerance(0.90, 0.1, 100),
        delivery_probabilities=np.ones(nodes), mode="bounded_mixture",
        maximum_hypotheses=4, threshold=1.0e12,
        local_sink_index=4, maximum_expected_receiver_age=8,
    )

    assert action.steps[0].selected == tuple(range(nodes))
    assert action.steps[8].selected == tuple(range(nodes))
    assert all(step.selected == (4,) for step in action.steps[1:8])


def test_hybrid_infinite_override_matches_h12_plus_always_local_sink() -> None:
    steps, nodes = 90, 5
    time = np.arange(steps, dtype=np.float64)
    values = np.column_stack([
        np.sin(time / (7.0 + node)) + node * 0.1 for node in range(nodes)
    ])
    observed = np.ones_like(values, dtype=bool)
    model, calibration = _model(nodes), _calibration()
    indices = range(10, 80)
    base = build_action_trace(
        values, observed, indices, model, calibration, (0, 1, 2, 3),
        "event_r20", budget_count=4, heartbeat_max_age=12,
        event_threshold_multipliers=np.ones(nodes),
    )
    hybrid, overrides = build_hybrid_receiver_action(
        values, observed, indices, model, calibration,
        MaterialTolerance(0.90, 0.1, 100),
        event_threshold_multipliers=np.ones(nodes),
        delivery_probabilities=np.ones(nodes), threshold=1.0e12,
        maximum_hypotheses=4, base_heartbeat_max_age=12, local_sink_index=4,
    )

    assert tuple(step.selected for step in hybrid.steps) == tuple(
        tuple(sorted(set(step.selected) | {4})) for step in base.steps
    )
    assert overrides == 0


def test_hybrid_fit_uses_only_remaining_periodic_work_budget() -> None:
    steps, nodes = 90, 5
    time = np.arange(steps, dtype=np.float64)
    values = np.column_stack([
        np.sin(time / (7.0 + node)) + node * 0.1 for node in range(nodes)
    ])
    observed = np.ones_like(values, dtype=bool)
    fitted = fit_hybrid_receiver_calibration(
        values, observed, range(10, 80), _model(nodes), _calibration(),
        MaterialTolerance(0.90, 0.1, 100), (0, 1, 2, 3),
        event_threshold_multipliers=np.ones(nodes),
        delivery_probabilities=np.asarray([0.35, 0.50, 0.65, 0.80, 1.0]),
        expected_work_weights=np.asarray([5.0, 4.0, 3.0, 2.0, 0.0]),
        maximum_hypotheses=4, base_heartbeat_max_age=12,
        threshold_grid_quantiles=65, local_sink_index=4,
    )

    assert fitted.achieved_expected_work <= fitted.target_expected_work
    assert fitted.achieved_network_reports <= fitted.target_network_reports
    assert fitted.safety_override_reports > 0


def test_block_feedback_bitmap_is_exact_and_outcome_key_hides_contents() -> None:
    packet = BlockFeedbackPacket(7, 4, 3, bitmap_from_indices(3, (0, 2)), 1)
    changed = replace(packet, success_bitmap=bitmap_from_indices(3, (1,)))

    assert [packet.delivered_for(node) for node in range(3)] == [True, False, True]
    assert keyed_block_feedback_uniform(9, "fixture", packet, "3", "2", 1, "block_feedback_data") == (
        keyed_block_feedback_uniform(9, "fixture", changed, "3", "2", 1, "block_feedback_data")
    )


def test_reliable_block_feedback_is_forwarded_once_per_tree_edge() -> None:
    tree = _tree(1.0)
    packet = BlockFeedbackPacket(7, 4, 3, 0b101, 1)
    result = simulate_block_feedback_broadcast(
        tree, packet, transport_seed=9, max_retries=1,
        frame_overhead_bytes=9, ack_bytes=4, bitrate_bps=250_000,
        propagation_delay_us=1, ack_turnaround_us=192,
        retry_backoff_us=320, outcome_namespace="fixture",
    )

    assert all(row.delivered for row in result.outcomes)
    assert result.totals.hop_attempts == 2
    assert result.totals.ack_attempts == 2
    assert result.totals.tx_bytes == result.totals.rx_bytes == 28
    assert result.scheduled_data_listener_units == 4
    assert result.active_frame_listener_lower_bound == 4
    assert result.totals.logical_payload_bytes == 1
    assert expected_block_feedback_combined_bytes(
        tree, payload_bytes=1, frame_overhead_bytes=9, ack_bytes=4,
        max_retries=1,
    ) == 56.0


def test_feedback_fit_reserves_fixed_expected_work_without_task_labels() -> None:
    steps, nodes = 90, 5
    time = np.arange(steps, dtype=np.float64)
    values = np.column_stack([
        np.sin(time / (7.0 + node)) + node * 0.1 for node in range(nodes)
    ])
    observed = np.ones_like(values, dtype=bool)
    model, calibration = _model(nodes), _calibration()
    tolerance = MaterialTolerance(0.90, 0.1, 100)
    probabilities = np.asarray([0.35, 0.50, 0.65, 0.80, 1.0])
    work = np.asarray([5.0, 4.0, 3.0, 2.0, 0.0])
    indices = range(10, 80)
    without = fit_receiver_belief_calibration(
        values, observed, indices, model, calibration, tolerance, (0, 1, 2, 3),
        delivery_probabilities=probabilities, expected_work_weights=work,
        mode="bounded_mixture", maximum_hypotheses=4,
        threshold_grid_quantiles=65, local_sink_index=4,
    )
    reserved = fit_receiver_belief_calibration(
        values, observed, indices, model, calibration, tolerance, (0, 1, 2, 3),
        delivery_probabilities=probabilities, expected_work_weights=work,
        mode="bounded_mixture", maximum_hypotheses=4,
        threshold_grid_quantiles=65, local_sink_index=4,
        fixed_expected_work=200.0,
    )

    assert reserved.fixed_expected_work == 200.0
    assert reserved.achieved_expected_work <= reserved.target_expected_work
    assert reserved.achieved_measurement_expected_work < (
        without.achieved_measurement_expected_work
    )
    assert reserved.threshold >= without.threshold


def test_failed_parent_suppresses_descendant_transmission_but_not_schedule() -> None:
    tree = _tree(0.2)
    packet = BlockFeedbackPacket(7, 4, 3, 0b111, 1)
    result = next(
        row for seed in range(1000)
        if not (row := simulate_block_feedback_broadcast(
            tree, packet, transport_seed=seed, max_retries=0,
            frame_overhead_bytes=9, ack_bytes=4, bitrate_bps=250_000,
            propagation_delay_us=1, ack_turnaround_us=192,
            retry_backoff_us=320, outcome_namespace="ancestor-loss",
        )).outcomes[1].delivered
    )

    assert not result.outcomes[0].delivered
    assert not result.outcomes[1].delivered
    assert result.totals.hop_attempts == 1
    assert result.scheduled_data_listener_units == 2
    assert result.totals.failed_packets == 1


def test_block_feedback_rejects_noncanonical_payload_and_indices() -> None:
    with pytest.raises(ValueError, match="packet is invalid"):
        BlockFeedbackPacket(7, 4, 20, 0, 2)
    with pytest.raises(ValueError, match="delivered index"):
        bitmap_from_indices(3, (3,))
    assert math.ceil(20 / 8) == 3


def _run_fixture(seed: int, period: int | None):
    generator = np.random.default_rng(37)
    steps, nodes = 100, 3
    latent = np.sin(np.arange(steps) / 8.0)
    values = np.column_stack([
        latent + node * 0.15 + generator.normal(0.0, 0.04, steps)
        for node in range(nodes)
    ])
    observed = np.ones_like(values, dtype=bool)
    tree = _tree(0.55)
    probabilities = expected_delivery_probabilities(
        tree, ("1", "2", "3"), max_retries=1
    )
    return run_receiver_belief_mechanism(
        raw_values=values,
        observed=observed,
        indices=tuple(range(20, 90)),
        model=_model(nodes),
        calibration=_calibration(),
        tolerance=MaterialTolerance(0.90, 0.1, 100),
        tree=tree,
        node_ids=("1", "2", "3"),
        fit_availability=np.ones(nodes),
        delivery_probabilities=probabilities,
        mechanism=ReceiverBeliefMechanism(
            "event_r20_receiver_fixture", "bounded_mixture", 2.0, 4, period
        ),
        transport_seed=seed,
        outcome_namespace="receiver-belief-fixture",
        transport={
            "max_retries": 1,
            "frame_overhead_bytes": 9,
            "ack_frame_bytes": 4,
            "bitrate_bps": 250_000,
            "propagation_delay_us": 1,
            "ack_turnaround_us": 192,
            "retry_backoff_us": 320,
            "deadline_us": 100_000,
            "measurement_payload_bytes": 2,
        },
        metric_block_steps=8,
    )


def test_no_feedback_actions_are_independent_of_hidden_transport_outcomes() -> None:
    left, right = _run_fixture(11, None), _run_fixture(97, None)

    assert left.summary["action_sha256"] == right.summary["action_sha256"]
    assert left.summary["receiver_belief"]["state_sha256"] == (
        right.summary["receiver_belief"]["state_sha256"]
    )
    assert left.summary["network"]["feedback"]["blocks_generated"] == 0
    assert left.summary["network"]["forward"]["transport_key_schema"] == "edge_v2"
    assert left.summary["network"]["root_local_report_uses"] == len(
        left.decoded.predictions
    )
    assert left.summary["network"]["measurement_requested_network_reports"] == (
        left.summary["reports"] - left.summary["network"]["root_local_report_uses"]
    )


def test_block_feedback_is_paid_delayed_and_joined_with_forward_work() -> None:
    no_feedback = _run_fixture(11, None)
    block = _run_fixture(11, 4)
    network = block.summary["network"]

    assert network["feedback"]["blocks_generated"] == 17
    assert network["feedback"]["logical_payload_bytes"] == 17
    assert network["feedback"]["scheduled_listener_units"] > 0
    assert network["tx_bytes"] == (
        network["forward"]["tx_bytes"] + network["feedback"]["tx_bytes"]
    )
    assert network["requested_network_reports"] == (
        network["measurement_requested_network_reports"] + 17
    )
    assert network["transport_action_sha256"] == network["forward"][
        "transport_action_sha256"
    ]
    assert len(network["transport_action_sha256"]) == 64
    assert block.summary["receiver_belief"]["feedback_updates_applied"] > 0
    assert block.summary["boundaries"][
        "block_feedback_visible_no_earlier_than_next_ordinal"
    ]
    assert no_feedback.summary["network"]["tx_bytes"] < network["tx_bytes"]
