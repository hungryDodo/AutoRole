from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.experiment.persistent_signed_spatial_sketch_step_end import (
    DECODE_MARGIN_US,
    EngineeringStepEndPredictionRegistry,
    STEP_DURATION_US,
    STEP_END_ISSUE_CUT,
    TRANSPORT_WINDOW_US,
    StepEndPredictionRegistry,
    StepEndSinkInput,
    StepEndTaskDelivery,
    project_step_end_sink_input,
)
from autorole.sim.causal_physical_episode import (
    CausalEpisodeSpec,
    CausalPhysicalEpisode,
)
from autorole.sim.episode_types import FastDecision, PowerIntent, ResourceState
from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.persistent_fault_tapes import (
    PersistentFaultSpec,
    generate_persistent_fault_tape,
)
from autorole.sim.persistent_link_tapes import (
    PersistentLinkAvailabilitySpec,
    generate_persistent_link_availability_tape,
)
from autorole.sim.persistent_physical_tasks import (
    SignedMultiEventSpec,
    generate_signed_multi_event_tape,
)
from autorole.sim.persistent_resource_tape import (
    PersistentResourceSpec,
    generate_persistent_resource_tape,
)
from autorole.sim.physical_world import (
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)
from autorole.sim.routed_event_transport_types import (
    DeliveredPayload,
    SemanticPacketKey,
)


TREE_SHA = "a" * 64
BASIS_SHA = "b" * 64
DECODER_COMPUTE_UNITS = 4
FOLD_INPUTS: list[StepEndSinkInput] = []


def _signed_first(payload: bytes) -> int:
    value = payload[0]
    return value if value < 128 else value - 256


def _fixture_decoder_fold(
    prior_values_q7: tuple[int, ...], sink_input: StepEndSinkInput
) -> tuple[int, ...]:
    fields = frozenset(vars(sink_input))
    assert fields == {
        "step",
        "local_sample_q7",
        "task_deliveries",
        "consumer_compute_realized",
        "local_reset",
        "public_tree_sha256",
        "public_basis_sha256",
    }
    forbidden = {
        "episode", "task_tape", "future", "all_nodes", "pre_sense",
        "post_sense", "fault_tape", "resource_tape", "batch",
    }
    assert not fields & forbidden
    FOLD_INPUTS.append(sink_input)
    values = list(prior_values_q7)
    if sink_input.local_sample_q7 is not None:
        values[0] = sink_input.local_sample_q7
    for delivery in sink_input.task_deliveries:
        values[delivery.source] = _signed_first(delivery.payload)
    return tuple(values)


def _state() -> ResourceState:
    return ResourceState(
        sensing_budget=8,
        compute_budget_units=64,
        listen_budget_us=800_000,
        tx_budget_bytes=64,
        relay_budget_logical_byte_hops=32,
        max_payload_bytes=8,
        max_hops=3,
    )


def _awake(*, compute_tier: str = "tiny") -> PowerIntent:
    return PowerIntent(
        sleep=False,
        sense=True,
        compute_tier=compute_tier,
        radio_on=True,
        listen_us=TRANSPORT_WINDOW_US,
        relay_ready=False,
        hop_limit=1,
    )


def _power_intents(nodes: int) -> tuple[PowerIntent, ...]:
    return tuple(
        _awake(compute_tier="rich" if node == 0 else "tiny")
        for node in range(nodes)
    )


def _direct_fixture(*, future_payload: bytes | None = None):
    nodes = 3
    steps = 24
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=nodes,
        layout_seed=4101,
        extent_m=(80.0, 100.0),
        sensing_neighbors=2,
    ))
    graph = world.radio_graph(RadioGraphSpec(
        kind="geometric_radius", seed=4103, max_range_m=200.0
    ))
    task = generate_signed_multi_event_tape(world, SignedMultiEventSpec(
        steps=steps, event_seed=4105, background_seed=4107
    ))
    faults = generate_persistent_fault_tape(world, PersistentFaultSpec(
        steps=steps,
        fault_seed=4109,
        enabled=False,
        sensor_fault_probability=0.0,
        node_fault_probability=0.0,
        minimum_duration=1,
        maximum_duration=1,
        recovery_tail_steps=2,
    ))
    links = generate_persistent_link_availability_tape(
        graph,
        PersistentLinkAvailabilitySpec(
            steps=steps,
            fault_seed=4111,
            enabled=False,
            link_fault_probability=0.0,
            minimum_duration=1,
            maximum_duration=1,
            recovery_tail_steps=2,
        ),
    )
    resources = generate_persistent_resource_tape(world, PersistentResourceSpec(
        steps=steps,
        resource_seed=4113,
        cadence_steps=8,
        enabled=False,
        scarcity_probability=0.0,
        minimum_scarce_epochs=1,
        maximum_scarce_epochs=1,
        recovery_tail_epochs=1,
        normal_harvest_units=2,
        scarce_harvest_units=1,
        initial_battery_units=8192,
        battery_capacity_units=8192,
    ))
    episode = CausalPhysicalEpisode(
        world,
        graph,
        task,
        faults,
        links,
        resources,
        tuple(_state() for _ in range(nodes)),
        transport_seed=4115,
        spec=CausalEpisodeSpec(
            step_duration_us=STEP_DURATION_US, ack_delay_steps=1
        ),
        radio=RadioProfile(
            bitrate_bps=1_000_000,
            frame_overhead_bytes=2,
            ack_bytes=1,
            propagation_delay_us=0,
            ack_turnaround_us=1,
            retry_backoff_us=5,
            max_retries=0,
        ),
        burst_loss=BurstLossConfig(
            good_drop_probability=0.0,
            bad_drop_probability=0.0,
            good_to_bad_probability=0.0,
            bad_to_good_probability=0.0,
        ),
    )
    pre0 = episode.begin_step()
    assert all(not row.observation.messages for row in pre0)
    post0 = episode.commit_power_intents(_power_intents(nodes))
    sample = post0[1].observation.current_sample_q7
    assert sample is not None
    decisions = [FastDecision.silent() for _ in range(nodes)]
    decisions[1] = FastDecision(
        bytes((sample & 0xFF,)), 0, 17, "task", 1
    )
    receipt = episode.commit_fast_decisions(tuple(decisions))
    assert not hasattr(receipt, "batch")
    with pytest.raises(RuntimeError, match="sealed"):
        episode.take_evaluator_results()

    pre1 = episode.begin_step()
    for step in (1, 2):
        if step == 1:
            posts = episode.commit_power_intents(_power_intents(nodes))
        else:
            episode.begin_step()
            posts = episode.commit_power_intents(_power_intents(nodes))
        assert posts[0].observation.current_sample_q7 is not None
        decisions = [FastDecision.silent() for _ in range(nodes)]
        if step == 2 and future_payload is not None:
            decisions[2] = FastDecision(future_payload, 0, 31, "task", 1)
        episode.commit_fast_decisions(tuple(decisions))
    while episode.phase != "complete":
        episode.begin_step()
        episode.commit_power_intents(tuple(
            PowerIntent.sleeping() for _ in range(nodes)
        ))
        episode.commit_fast_decisions(tuple(
            FastDecision.silent() for _ in range(nodes)
        ))
    return receipt, pre1, episode.take_evaluator_results(), sample


def _registry() -> StepEndPredictionRegistry:
    registry = StepEndPredictionRegistry(
        3,
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
        decoder_fold=_fixture_decoder_fold,
        expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
    )
    assert isinstance(registry, EngineeringStepEndPredictionRegistry)
    return registry


def _replace_node0_resource(
    result, *, resource, pre_sense=None, post_sense=None
):
    resources = list(result.resources)
    resources[0] = resource
    ledgers = list(result.node_ledgers)
    ledgers[0] = replace(
        ledgers[0],
        requested_resource=resource.accounting.requested,
        realized_resource=resource.accounting.realized,
    )
    return replace(
        result,
        pre_sense=result.pre_sense if pre_sense is None else pre_sense,
        post_sense=result.post_sense if post_sense is None else post_sense,
        resources=tuple(resources),
        node_ledgers=tuple(ledgers),
    )


def _without_node0_compute(result):
    resource = result.resources[0]
    realized = replace(resource.accounting.realized, compute_units=0)
    unavailable = replace(
        resource,
        fault_state=replace(resource.fault_state, compute_available=False),
        accounting=replace(resource.accounting, realized=realized),
    )
    return _replace_node0_resource(result, resource=unavailable)


def _with_node0_reset(result):
    pre_rows = list(result.pre_sense)
    post_rows = list(result.post_sense)
    pre_observation = replace(pre_rows[0].observation, local_reset=True)
    post_observation = replace(post_rows[0].observation, local_reset=True)
    pre_rows[0] = replace(pre_rows[0], observation=pre_observation)
    post_rows[0] = replace(post_rows[0], observation=post_observation)
    resource = replace(
        result.resources[0],
        pre_sense=pre_observation,
        post_sense=post_observation,
    )
    return _replace_node0_resource(
        result,
        resource=resource,
        pre_sense=tuple(pre_rows),
        post_sense=tuple(post_rows),
    )


def _with_current_delivery(result, *, source: int, slot: int, payload: bytes, at_us: int):
    delivery = DeliveredPayload(
        key=SemanticPacketKey(result.step, slot, source, 0, "task"),
        receiver=0,
        payload=payload,
        received_at_us=result.step * STEP_DURATION_US + at_us,
    )
    return replace(
        result,
        batch=replace(
            result.batch,
            deliveries=result.batch.deliveries + (delivery,),
        ),
    )


def test_direct_delivery_is_actor_visible_at_t_plus_one_but_decodes_at_t_step_end() -> None:
    FOLD_INPUTS.clear()
    receipt, pre1, results, remote_sample = _direct_fixture()
    [mailbox] = pre1[0].observation.messages
    assert mailbox.packet_step == receipt.step == 0
    assert mailbox.available_step == 1
    assert mailbox.payload_q7 == (remote_sample,)

    view = project_step_end_sink_input(
        results[0],
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
        expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
    )
    [delivery] = view.task_deliveries
    assert delivery.packet_step == 0 and delivery.source == 1
    assert delivery.received_at_us <= TRANSPORT_WINDOW_US
    assert _signed_first(delivery.payload) == remote_sample
    assert view.consumer_compute_realized is True

    row = _registry().append(results[0])
    assert row.target_step == 0 and row.values_q7[1] == remote_sample
    assert row.issued_cut == STEP_END_ISSUE_CUT
    assert row.transport_deadline_us == TRANSPORT_WINDOW_US
    assert row.prediction_time_us == STEP_DURATION_US
    assert row.prediction_time_us - row.transport_deadline_us == DECODE_MARGIN_US
    assert row.scientific_evidence is False
    assert row.admission_eligible is False
    assert FOLD_INPUTS == [view]


def test_projection_is_narrow_and_excludes_late_or_non_task_payloads() -> None:
    _, _, results, _ = _direct_fixture()
    result = results[0]
    at_cut = DeliveredPayload(
        SemanticPacketKey(0, 18, 2, 0, "task"), 0, b"\x12", TRANSPORT_WINDOW_US
    )
    late = DeliveredPayload(
        SemanticPacketKey(0, 19, 2, 0, "task"),
        0,
        b"\x13",
        TRANSPORT_WINDOW_US + 1,
    )
    control = DeliveredPayload(
        SemanticPacketKey(0, 20, 2, 0, "control"), 0, b"\x14", 100
    )
    changed = replace(result, batch=replace(
        result.batch, deliveries=result.batch.deliveries + (late, control)
    ))
    view = project_step_end_sink_input(
        changed,
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
        expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
    )
    assert tuple(row.semantic_slot for row in view.task_deliveries) == (17,)
    assert all(row.received_at_us <= TRANSPORT_WINDOW_US for row in view.task_deliveries)
    StepEndSinkInput(
        step=0,
        local_sample_q7=0,
        task_deliveries=(StepEndTaskDelivery(0, 18, 2, b"\x12", at_cut.received_at_us),),
        consumer_compute_realized=True,
        local_reset=False,
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
    )

    unpaid_at_cut = replace(result, batch=replace(
        result.batch, deliveries=result.batch.deliveries + (at_cut,)
    ))
    with pytest.raises(ValueError, match="lacks one matching"):
        project_step_end_sink_input(
            unpaid_at_cut,
            public_tree_sha256=TREE_SHA,
            public_basis_sha256=BASIS_SHA,
            expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
        )

    wrong_step = replace(
        late,
        key=SemanticPacketKey(1, 21, 2, 0, "task"),
        received_at_us=100,
    )
    poisoned = replace(result, batch=replace(
        result.batch, deliveries=result.batch.deliveries + (wrong_step,)
    ))
    with pytest.raises(ValueError, match="current batch step"):
        project_step_end_sink_input(
            poisoned,
            public_tree_sha256=TREE_SHA,
            public_basis_sha256=BASIS_SHA,
            expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
        )
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        project_step_end_sink_input(
            result,
            public_tree_sha256=TREE_SHA.upper(),
            public_basis_sha256=BASIS_SHA,
            expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
        )


def test_append_only_fold_holds_unavailable_output_resets_decoder_and_never_backfills() -> None:
    FOLD_INPUTS.clear()
    _, _, results_a, _ = _direct_fixture(future_payload=b"\x21")
    _, _, results_b, _ = _direct_fixture(future_payload=b"\x37")
    unavailable_a = _without_node0_compute(results_a[1])
    unavailable_b = _without_node0_compute(results_b[1])
    assert project_step_end_sink_input(
        unavailable_a,
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
        expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
    ).consumer_compute_realized is False
    future_a = _with_node0_reset(results_a[2])
    future_b = _with_node0_reset(results_b[2])

    first = _registry()
    row0 = first.append(results_a[0])
    row1 = first.append(unavailable_a)
    frozen_prefix = first.rows
    row2a = first.append(future_a)
    assert row1.issued is False and row1.application_age_steps == 1
    assert row1.values_q7 == row0.values_q7
    assert row2a.decoder_reset is True and row2a.application_age_steps == 0
    assert row2a.values_q7[1] == 0
    assert row2a.values_q7[2] == 33
    assert first.rows[:2] == frozen_prefix
    with pytest.raises(ValueError, match="consecutive"):
        first.append(future_b)

    second = _registry()
    second.append(results_b[0])
    second.append(unavailable_b)
    row2b = second.append(future_b)
    assert second.rows[:2] == frozen_prefix
    assert row2b.values_q7[2] == 55
    assert row2a != row2b
    assert first.complete(expected_steps=3) == first.rows


def test_compute_and_sample_provenance_fail_closed_and_fold_cannot_capture_context() -> None:
    _, _, results, _ = _direct_fixture()
    result = results[0]
    resource = result.resources[0]
    requested = replace(resource.accounting.requested, sensing_ops=0)
    unpaid = replace(resource, accounting=replace(resource.accounting, requested=requested))
    unpaid_result = _replace_node0_resource(result, resource=unpaid)
    view = project_step_end_sink_input(
        unpaid_result,
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
        expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
    )
    assert view.local_sample_q7 is None

    no_tier = replace(resource, intent=replace(resource.intent, compute_tier="none"))
    post_rows = list(result.post_sense)
    post_rows[0] = replace(post_rows[0], intent=no_tier.intent)
    no_tier = replace(no_tier, post_sense=post_rows[0].observation)
    no_tier_result = _replace_node0_resource(
        result, resource=no_tier, post_sense=tuple(post_rows)
    )
    assert project_step_end_sink_input(
        no_tier_result,
        public_tree_sha256=TREE_SHA,
        public_basis_sha256=BASIS_SHA,
        expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
    ).consumer_compute_realized is False

    no_requested = replace(
        resource,
        accounting=replace(
            resource.accounting,
            requested=replace(resource.accounting.requested, compute_units=0),
        ),
    )
    no_realized = replace(
        resource,
        accounting=replace(
            resource.accounting,
            realized=replace(resource.accounting.realized, compute_units=0),
        ),
    )
    for changed_resource in (no_requested, no_realized):
        changed = _replace_node0_resource(result, resource=changed_resource)
        assert project_step_end_sink_input(
            changed,
            public_tree_sha256=TREE_SHA,
            public_basis_sha256=BASIS_SHA,
            expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
        ).consumer_compute_realized is False

    hidden_context = object()

    def captured_fold(prior, sink_input):
        assert hidden_context is not None
        return prior

    with pytest.raises(ValueError, match="closures are forbidden"):
        StepEndPredictionRegistry(
            3,
            public_tree_sha256=TREE_SHA,
            public_basis_sha256=BASIS_SHA,
            decoder_fold=captured_fold,
            expected_decoder_compute_units=DECODER_COMPUTE_UNITS,
        )
    with pytest.raises(TypeError, match="sealed"):
        _registry().append({"task_tape": hidden_context})  # type: ignore[arg-type]


def test_unpaid_delivery_injection_is_rejected_without_mutating_registry() -> None:
    FOLD_INPUTS.clear()
    _, _, results, _ = _direct_fixture()
    registry = _registry()
    registry.append(results[0])
    prefix = registry.rows
    poisoned = _with_current_delivery(
        results[1], source=2, slot=99, payload=b"\x55", at_us=1_000
    )
    with pytest.raises(ValueError, match="lacks one matching"):
        registry.append(poisoned)
    assert registry.rows == prefix
    assert len(FOLD_INPUTS) == 1
