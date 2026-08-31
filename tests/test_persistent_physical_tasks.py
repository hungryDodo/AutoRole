from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json

import numpy as np
import pytest

from autorole.sim.persistent_fault_tapes import (
    PersistentFaultSpec,
    PersistentLinkAvailabilitySpec,
    directed_link_availability_at,
    generate_persistent_link_availability_tape,
    generate_persistent_fault_tape,
    link_available_at,
    link_index,
    validate_link_tape_graph,
)
from autorole.sim.persistent_physical_tasks import (
    EventRegionSpec,
    SignedMultiEventSpec,
    generate_event_region_tape,
    generate_signed_multi_event_tape,
)
from autorole.sim.persistent_task_scoring import (
    score_event_region,
    score_fault_state,
    score_signed_field_reconstruction,
)
from autorole.sim.persistent_task_admission import (
    score_admission_event_region,
    score_admission_fault_state,
    score_admission_signed_reconstruction,
)
from autorole.sim.physical_world import (
    PhysicalRadioGraph,
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)
from autorole.sim.routed_event_transport_types import DirectedLinkAvailability


def _world(nodes: int) -> PhysicalWorld:
    return PhysicalWorld.generate(
        PhysicalWorldSpec(
            node_count=nodes,
            layout_seed=71,
            extent_m=(80.0, 120.0),
            sensing_neighbors=min(4, nodes - 1),
        )
    )


def _strict_json(value: dict[str, object]) -> None:
    json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _dense_graph(nodes: int, *, layout_seed: int = 71) -> PhysicalRadioGraph:
    world = PhysicalWorld.generate(
        PhysicalWorldSpec(
            node_count=nodes,
            layout_seed=layout_seed,
            extent_m=(80.0, 120.0),
            sensing_neighbors=min(4, nodes - 1),
        )
    )
    return world.radio_graph(
        RadioGraphSpec(kind="geometric_radius", seed=17, max_range_m=200.0)
    )


def test_signed_field_seed_domains_are_isolated_and_tape_is_immutable() -> None:
    world = _world(12)
    spec = SignedMultiEventSpec(steps=24, event_seed=101, background_seed=202)
    base = generate_signed_multi_event_tape(world, spec)
    repeated = generate_signed_multi_event_tape(world, spec)
    changed_event = generate_signed_multi_event_tape(
        world, replace(spec, event_seed=102)
    )
    changed_background = generate_signed_multi_event_tape(
        world, replace(spec, background_seed=203)
    )

    assert base.tape_sha256 == repeated.tape_sha256
    np.testing.assert_array_equal(base.values_q7, repeated.values_q7)
    np.testing.assert_array_equal(base.backgrounds, changed_event.backgrounds)
    assert not np.array_equal(base.event_centers_m, changed_event.event_centers_m)
    np.testing.assert_array_equal(
        base.event_centers_m, changed_background.event_centers_m
    )
    np.testing.assert_array_equal(
        base.event_amplitudes, changed_background.event_amplitudes
    )
    assert not np.array_equal(base.backgrounds, changed_background.backgrounds)
    _strict_json(base.manifest())

    with pytest.raises(ValueError):
        base.values_q7[0, 0] = 0
    with pytest.raises(FrozenInstanceError):
        base.spec.steps = 25


def test_common_node_task_and_fault_tapes_are_prefix_stable_across_n() -> None:
    small_world = _world(5)
    large_world = _world(20)
    np.testing.assert_array_equal(
        small_world.positions_m, large_world.positions_m[:5]
    )

    signed_spec = SignedMultiEventSpec(steps=21, event_seed=303, background_seed=404)
    signed_small = generate_signed_multi_event_tape(small_world, signed_spec)
    signed_large = generate_signed_multi_event_tape(large_world, signed_spec)
    np.testing.assert_array_equal(
        signed_small.event_centers_m, signed_large.event_centers_m
    )
    np.testing.assert_array_equal(
        signed_small.event_amplitudes, signed_large.event_amplitudes
    )
    np.testing.assert_array_equal(
        signed_small.backgrounds, signed_large.backgrounds[:, :5]
    )
    np.testing.assert_array_equal(
        signed_small.values_q7, signed_large.values_q7[:, :5]
    )

    region_spec = EventRegionSpec(steps=21, event_seed=505)
    region_small = generate_event_region_tape(small_world, region_spec)
    region_large = generate_event_region_tape(large_world, region_spec)
    np.testing.assert_array_equal(
        region_small.event_active, region_large.event_active
    )
    np.testing.assert_array_equal(
        region_small.event_centers_m, region_large.event_centers_m
    )
    np.testing.assert_array_equal(
        region_small.event_region, region_large.event_region[:, :5]
    )
    np.testing.assert_array_equal(region_small.signal, region_large.signal[:, :5])

    fault_spec = PersistentFaultSpec(
        steps=21,
        fault_seed=606,
        sensor_fault_probability=1.0,
        node_fault_probability=1.0,
        maximum_duration=8,
    )
    fault_small = generate_persistent_fault_tape(small_world, fault_spec)
    fault_large = generate_persistent_fault_tape(large_world, fault_spec)
    for name in (
        "latent_sensor_fault",
        "latent_node_fault",
        "latent_sensor_bias_q7",
        "sensor_fault",
        "node_fault",
        "sensor_bias_q7",
    ):
        np.testing.assert_array_equal(
            getattr(fault_small, name), getattr(fault_large, name)[:, :5]
        )


def test_signed_field_truth_contains_negative_and_positive_values() -> None:
    tape = generate_signed_multi_event_tape(
        _world(20),
        SignedMultiEventSpec(steps=30, event_seed=707, background_seed=808),
    )

    assert np.any(tape.event_amplitudes < 0.0)
    assert np.any(tape.event_amplitudes > 0.0)
    assert np.any(tape.values_q7 < 0)
    assert np.any(tape.values_q7 > 0)
    assert tape.manifest()["normalization"] == (
        "pointwise_clip_no_cross_node_centering"
    )


def test_event_region_has_seeded_absent_and_active_truth() -> None:
    world = _world(12)
    tape = generate_event_region_tape(
        world,
        EventRegionSpec(
            steps=30,
            event_seed=909,
            region_radius_m=140.0,
            event_sigma_m=30.0,
        ),
    )
    absent = ~tape.event_active
    active = tape.event_active

    assert np.any(absent)
    assert np.any(active)
    assert not tape.event_active[0]
    assert not tape.event_active[-1]
    np.testing.assert_array_equal(tape.center_valid, active)
    assert not np.any(tape.event_region[absent])
    assert not np.any(tape.signal[absent])
    assert not np.any(tape.signal_q7[absent])
    assert np.all(tape.event_region[active])
    assert np.all(tape.signal[active] > 0.0)

    manifest = tape.manifest()
    assert manifest["activation_schedule"] == (
        "seeded_single_contiguous_interval_with_absent_prefix_and_suffix"
    )
    assert manifest["active_stop_step_exclusive"] > manifest["active_start_step"]
    _strict_json(manifest)

    intervals = set()
    for seed in range(12):
        candidate = generate_event_region_tape(
            world, EventRegionSpec(steps=30, event_seed=seed)
        )
        candidate_manifest = candidate.manifest()
        intervals.add(
            (
                candidate_manifest["active_start_step"],
                candidate_manifest["active_stop_step_exclusive"],
            )
        )
    assert len(intervals) > 1


def test_fault_and_no_fault_twins_share_the_complete_latent_tape() -> None:
    world = _world(10)
    enabled_spec = PersistentFaultSpec(
        steps=24,
        fault_seed=1001,
        enabled=True,
        sensor_fault_probability=1.0,
        node_fault_probability=1.0,
        maximum_duration=8,
    )
    enabled = generate_persistent_fault_tape(world, enabled_spec)
    disabled = generate_persistent_fault_tape(
        world, replace(enabled_spec, enabled=False)
    )

    assert enabled.latent_sha256 == disabled.latent_sha256
    assert enabled.tape_sha256 != disabled.tape_sha256
    for name in (
        "latent_sensor_fault",
        "latent_node_fault",
        "latent_sensor_bias_q7",
    ):
        np.testing.assert_array_equal(getattr(enabled, name), getattr(disabled, name))
    assert np.any(enabled.sensor_fault)
    assert np.any(enabled.node_fault)
    assert np.any(enabled.sensor_bias_q7)
    assert not np.any(disabled.sensor_fault)
    assert not np.any(disabled.node_fault)
    assert not np.any(disabled.sensor_bias_q7)
    _strict_json(enabled.manifest())
    _strict_json(disabled.manifest())


def test_link_availability_twin_seed_and_graph_binding() -> None:
    graph = _dense_graph(8)
    spec = PersistentLinkAvailabilitySpec(
        steps=24,
        fault_seed=1301,
        enabled=True,
        link_fault_probability=1.0,
        minimum_duration=3,
        maximum_duration=8,
        recovery_tail_steps=4,
    )
    enabled = generate_persistent_link_availability_tape(graph, spec)
    disabled = generate_persistent_link_availability_tape(
        graph, replace(spec, enabled=False)
    )
    changed_seed = generate_persistent_link_availability_tape(
        graph, replace(spec, fault_seed=1302)
    )

    assert enabled.coordinate_sha256 == graph.coordinate_sha256
    assert enabled.graph_sha256 == graph.graph_sha256
    assert enabled.latent_sha256 == disabled.latent_sha256
    assert enabled.tape_sha256 != disabled.tape_sha256
    np.testing.assert_array_equal(enabled.edge_endpoints, disabled.edge_endpoints)
    np.testing.assert_array_equal(
        enabled.latent_link_available, disabled.latent_link_available
    )
    assert np.any(~enabled.link_available)
    assert np.all(disabled.link_available)
    assert not np.array_equal(
        enabled.latent_link_available, changed_seed.latent_link_available
    )
    assert enabled.latent_sha256 != changed_seed.latent_sha256
    validate_link_tape_graph(enabled, graph)

    same_world = PhysicalWorld.generate(graph.world_spec)
    sparse_graph = same_world.radio_graph(
        RadioGraphSpec(kind="geometric_radius", seed=17, max_range_m=50.0)
    )
    assert sparse_graph.graph_sha256 != graph.graph_sha256
    with pytest.raises(ValueError, match="not bound"):
        validate_link_tape_graph(enabled, sparse_graph)
    foreign_graph = _dense_graph(8, layout_seed=72)
    assert foreign_graph.coordinate_sha256 != graph.coordinate_sha256
    foreign_tape = generate_persistent_link_availability_tape(foreign_graph, spec)
    assert foreign_tape.latent_sha256 != enabled.latent_sha256
    with pytest.raises(ValueError, match="not bound"):
        validate_link_tape_graph(enabled, foreign_graph)

    gated_step = int(np.flatnonzero(np.any(~enabled.link_available, axis=1))[0])
    directed = directed_link_availability_at(gated_step, enabled, graph)
    assert isinstance(directed, DirectedLinkAvailability)
    assert directed.step == gated_step
    expected_directed: set[tuple[int, int]] = set()
    for edge_index in np.flatnonzero(~enabled.link_available[gated_step]):
        left, right = (int(value) for value in enabled.edge_endpoints[edge_index])
        expected_directed.update(((left, right), (right, left)))
    assert directed.unavailable_links == frozenset(expected_directed)
    assert directed_link_availability_at(gated_step, disabled, graph) == (
        DirectedLinkAvailability(step=gated_step)
    )
    with pytest.raises(ValueError, match="not bound"):
        directed_link_availability_at(gated_step, enabled, sparse_graph)
    with pytest.raises(ValueError, match="outside"):
        directed_link_availability_at(spec.steps, enabled, graph)

    first_left, first_right = (int(value) for value in enabled.edge_endpoints[0])
    first_index = link_index(first_left, first_right, enabled)
    assert first_index == link_index(first_right, first_left, enabled)
    for step in range(spec.steps):
        assert link_available_at(step, first_left, first_right, enabled) == (
            link_available_at(step, first_right, first_left, enabled)
        )
    with pytest.raises(ValueError):
        enabled.link_available[0, 0] = False
    _strict_json(enabled.manifest())
    _strict_json(disabled.manifest())


def test_link_availability_is_common_edge_prefix_stable_and_recovers() -> None:
    small_graph = _dense_graph(5)
    large_graph = _dense_graph(20)
    spec = PersistentLinkAvailabilitySpec(
        steps=28,
        fault_seed=1401,
        link_fault_probability=1.0,
        minimum_duration=4,
        maximum_duration=9,
        recovery_tail_steps=5,
    )
    small = generate_persistent_link_availability_tape(small_graph, spec)
    large = generate_persistent_link_availability_tape(large_graph, spec)
    common_edges = small.edge_endpoints.shape[0]

    np.testing.assert_array_equal(
        small.edge_endpoints, large.edge_endpoints[:common_edges]
    )
    np.testing.assert_array_equal(
        small.latent_link_available,
        large.latent_link_available[:, :common_edges],
    )
    for edge_index, (left_value, right_value) in enumerate(small.edge_endpoints):
        left, right = int(left_value), int(right_value)
        assert link_index(left, right, small) == edge_index
        unavailable = np.flatnonzero(~small.latent_link_available[:, edge_index])
        assert spec.minimum_duration <= unavailable.size <= spec.maximum_duration
        assert unavailable[0] >= 1
        assert np.all(np.diff(unavailable) == 1)
        recovery_start = int(unavailable[-1]) + 1
        recovery_stop = recovery_start + spec.recovery_tail_steps
        assert recovery_stop <= spec.steps
        assert np.all(
            small.latent_link_available[
                recovery_start:recovery_stop, edge_index
            ]
        )
        assert link_available_at(int(unavailable[0]), left, right, small) is False
        assert link_available_at(recovery_start, right, left, small) is True
    assert np.all(small.latent_link_available[-spec.recovery_tail_steps :])


def test_task_scorers_use_exact_case_denominators_and_finite_json() -> None:
    world = _world(6)
    signed = generate_signed_multi_event_tape(
        world, SignedMultiEventSpec(steps=12, event_seed=111, background_seed=222)
    )
    prediction = signed.values.astype(np.float64).copy()
    mask = np.zeros_like(signed.values, dtype=bool)
    selected = ((0, 0, 1.0), (2, 3, -2.0), (5, 1, 3.0))
    for step, node, residual in selected:
        mask[step, node] = True
        prediction[step, node] += residual
    signed_score = score_signed_field_reconstruction(
        prediction, signed, score_mask=mask
    )
    assert signed_score["scored_values"] == 3
    assert signed_score["mse_denominator"] == 3
    assert signed_score["squared_error_sum"] == pytest.approx(14.0)
    assert signed_score["absolute_error_sum"] == pytest.approx(6.0)
    assert signed_score["mse"] == pytest.approx(14.0 / 3.0)

    region = generate_event_region_tape(
        world, EventRegionSpec(steps=12, event_seed=333)
    )
    region_score = score_event_region(
        region.event_region.astype(np.float64),
        region,
        center_prediction_m=region.event_centers_m,
    )
    assert region_score["detection_denominator"] == 12 * 6
    assert region_score["localization_denominator"] == int(
        np.count_nonzero(region.event_active)
    )
    assert region_score["detection_brier"] == 0.0
    assert region_score["localization_rmse_m"] == 0.0

    absent_score = score_event_region(
        region.event_region.astype(np.float64),
        region,
        center_prediction_m=region.event_centers_m,
        step_mask=~region.event_active,
    )
    assert absent_score["detection_denominator"] == int(
        np.count_nonzero(~region.event_active) * 6
    )
    assert absent_score["localization_denominator"] == 0
    assert absent_score["localization_rmse_m"] == 0.0
    assert absent_score["localization_defined"] is False

    fault = generate_persistent_fault_tape(
        world,
        PersistentFaultSpec(
            steps=12,
            fault_seed=444,
            sensor_fault_probability=1.0,
            node_fault_probability=1.0,
            maximum_duration=6,
        ),
    )
    fault_mask = np.zeros_like(fault.sensor_fault, dtype=bool)
    fault_mask[0, :4] = True
    fault_truth = (fault.sensor_fault | fault.node_fault).astype(np.float64)
    fault_score = score_fault_state(
        fault_truth, fault, kind="any", score_mask=fault_mask
    )
    assert fault_score["scored_values"] == 4
    assert fault_score["brier_denominator"] == 4
    assert fault_score["brier"] == 0.0

    for result in (signed_score, region_score, absent_score, fault_score):
        _strict_json(result)


def test_extreme_motion_and_spatial_scales_fail_before_generation() -> None:
    world = _world(6)
    with pytest.raises(ValueError, match="velocity_std_m"):
        generate_signed_multi_event_tape(
            world,
            SignedMultiEventSpec(
                steps=8,
                event_seed=1,
                background_seed=2,
                velocity_std_m=1.0e300,
            ),
        )
    with pytest.raises(ValueError, match="maximum_speed_m"):
        generate_event_region_tape(
            world,
            EventRegionSpec(steps=8, event_seed=3, maximum_speed_m=1.0e300),
        )
    with pytest.raises(ValueError, match="event_sigma_m"):
        generate_event_region_tape(
            world,
            EventRegionSpec(steps=8, event_seed=4, event_sigma_m=1.0e300),
        )


def test_admission_scorers_lock_full_denominators() -> None:
    world = _world(8)
    signed = generate_signed_multi_event_tape(
        world,
        SignedMultiEventSpec(steps=24, event_seed=71, background_seed=73),
    )
    event = generate_event_region_tape(
        world, EventRegionSpec(steps=24, event_seed=79)
    )
    fault = generate_persistent_fault_tape(
        world, PersistentFaultSpec(steps=24, fault_seed=83)
    )

    signed_result = score_admission_signed_reconstruction(signed.values, signed)
    event_result = score_admission_event_region(
        event.event_active.astype(np.float64),
        event.event_region.astype(np.float64),
        event.event_centers_m,
        event,
    )
    fault_result = score_admission_fault_state(
        (fault.sensor_fault | fault.node_fault).astype(np.float64), fault
    )

    assert signed_result["admission_denominator"] == 24 * 8
    assert event_result["admission_detection_denominator"] == 24 * 8
    assert event_result["admission_localization_denominator"] == int(
        np.count_nonzero(event.event_active)
    )
    assert fault_result["admission_denominator"] == 24 * 8


def test_event_admission_cannot_omit_localization() -> None:
    world = _world(6)
    event = generate_event_region_tape(
        world, EventRegionSpec(steps=24, event_seed=89)
    )
    with pytest.raises(ValueError, match="requires a center prediction"):
        score_admission_event_region(
            event.event_active.astype(np.float64),
            event.event_region.astype(np.float64),
            None,  # type: ignore[arg-type]
            event,
        )
