"""Physical-world factory and write-free readiness for the spatial screen."""

from __future__ import annotations

import json

from autorole.experiment.persistent_signed_spatial_sketch_basis import (
    FixedSpatialSketchDecoder,
    build_fixed_geometry_basis,
)
from autorole.experiment.persistent_signed_spatial_sketch_codec import (
    IntegerLinearSketchCodec,
    SketchSpec,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    DirectCandidateContract,
    SeedCase,
    SpatialSketchContract,
    require_loaded_spatial_sketch_contract,
)
from autorole.experiment.persistent_signed_spatial_sketch_episode import (
    SealedSpatialEvaluator,
    SpatialRolloutRuntime,
)
from autorole.experiment.persistent_signed_spatial_sketch_topology import (
    build_rooted_tree,
)
from autorole.sim.causal_physical_episode import CausalPhysicalEpisode
from autorole.sim.causal_physical_episode_types import CausalEpisodeSpec
from autorole.sim.episode_types import ResourceState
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
from autorole.sim.physical_world import PhysicalWorld, PhysicalWorldSpec, RadioGraphSpec


def _initial_resource_state(contract: SpatialSketchContract) -> ResourceState:
    maximum_payload = max(row.wire_payload_bytes for row in contract.direct_candidates)
    return ResourceState(
        sensing_budget=contract.direct_screen.cadence_steps,
        compute_budget_units=16_384,
        listen_budget_us=contract.direct_screen.cadence_steps * contract.protocol.listen_window_us,
        tx_budget_bytes=16_384,
        relay_budget_logical_byte_hops=16_383,
        max_payload_bytes=maximum_payload,
        max_hops=contract.protocol.max_hops,
    )


def build_spatial_episode(
    contract: SpatialSketchContract,
    case: SeedCase,
    *,
    arm_name: str,
    candidate: DirectCandidateContract | None,
    static_reporters: tuple[int, ...] | None = None,
) -> tuple[SpatialRolloutRuntime, SealedSpatialEvaluator]:
    require_loaded_spatial_sketch_contract(contract)
    if not isinstance(case, SeedCase):
        raise ValueError("case must belong to the frozen spatial roster")
    if any(case is row for row in contract.fit_cases):
        roster = "fit"
    elif any(case is row for row in contract.tune_cases):
        roster = "tune"
    elif any(case is row for row in contract.admission_cases):
        roster = "admission"
        if not contract.execution.admission_actual_authorized:
            raise RuntimeError(
                "admission task materialization requires separate admission GO"
            )
    else:
        raise ValueError("case must belong to the frozen spatial roster")
    if candidate is not None and not any(candidate is row for row in contract.direct_candidates):
        raise ValueError("candidate must belong to the frozen spatial roster")
    if static_reporters is not None and tuple(static_reporters) not in (
        contract.direct_screen.static_candidate_reporters
    ):
        raise ValueError("static reporters must belong to the frozen five-set grid")
    document = contract.document
    physical, transport = document["physical"], document["transport"]
    assert isinstance(physical, dict) and isinstance(transport, dict)
    protocol = contract.protocol
    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=protocol.node_count,
        layout_seed=case.layout_seed,
        extent_m=tuple(physical["extent_m"]),
        sensing_neighbors=int(physical["sensing_neighbors"]),
    ))
    graph = world.radio_graph(RadioGraphSpec(
        kind=str(physical["radio_graph_kind"]),
        seed=case.radio_seed,
        max_range_m=float(physical["radio_max_range_m"]),
        link_retention_probability=float(physical["radio_link_retention_probability"]),
    ))
    tree = build_rooted_tree(graph, root_node=0, max_depth=protocol.max_hops)
    task = generate_signed_multi_event_tape(world, SignedMultiEventSpec(
        steps=protocol.steps,
        event_seed=case.event_seed,
        background_seed=case.background_seed,
        event_count=int(physical["event_count"]),
        event_sigma_m=float(physical["event_sigma_m"]),
    ))
    fault = generate_persistent_fault_tape(world, PersistentFaultSpec(
        steps=protocol.steps,
        fault_seed=case.fault_seed,
        enabled=True,
        sensor_fault_probability=float(physical["fault_sensor_probability"]),
        node_fault_probability=float(physical["fault_node_probability"]),
        minimum_duration=int(physical["fault_minimum_duration"]),
        maximum_duration=int(physical["fault_maximum_duration"]),
        recovery_tail_steps=int(physical["fault_recovery_tail_steps"]),
        sensor_bias_q7=int(physical["sensor_bias_q7"]),
    ))
    link = generate_persistent_link_availability_tape(
        graph,
        PersistentLinkAvailabilitySpec(
            steps=protocol.steps,
            fault_seed=case.link_seed,
            enabled=True,
            link_fault_probability=float(physical["link_fault_probability"]),
            minimum_duration=int(physical["link_minimum_duration"]),
            maximum_duration=int(physical["link_maximum_duration"]),
            recovery_tail_steps=int(physical["link_recovery_tail_steps"]),
        ),
    )
    resource = generate_persistent_resource_tape(world, PersistentResourceSpec(
        steps=protocol.steps,
        resource_seed=case.resource_seed,
        cadence_steps=contract.direct_screen.cadence_steps,
        enabled=True,
        scarcity_probability=float(physical["resource_scarcity_probability"]),
        minimum_scarce_epochs=int(physical["resource_minimum_scarce_epochs"]),
        maximum_scarce_epochs=int(physical["resource_maximum_scarce_epochs"]),
        recovery_tail_epochs=int(physical["resource_recovery_tail_epochs"]),
        normal_harvest_units=int(physical["resource_normal_harvest_units"]),
        scarce_harvest_units=int(physical["resource_scarce_harvest_units"]),
        initial_battery_units=int(physical["resource_initial_battery_units"]),
        battery_capacity_units=int(physical["resource_battery_capacity_units"]),
    ))
    radio = RadioProfile(**{
        key: transport[key]
        for key in (
            "bitrate_bps", "frame_overhead_bytes", "ack_bytes",
            "propagation_delay_us", "ack_turnaround_us", "interframe_gap_us",
            "retry_backoff_us", "max_retries",
        )
    })
    burst = BurstLossConfig(**{
        key: transport[key]
        for key in (
            "good_drop_probability", "bad_drop_probability",
            "good_to_bad_probability", "bad_to_good_probability",
        )
    })
    initial = _initial_resource_state(contract)
    episode = CausalPhysicalEpisode(
        world, graph, task, fault, link, resource,
        tuple(initial for _ in range(protocol.node_count)),
        transport_seed=case.transport_seed,
        spec=CausalEpisodeSpec(
            step_duration_us=protocol.step_duration_us,
            ack_delay_steps=protocol.ack_delay_steps,
        ),
        cost_model=contract.resource_cost,
        radio=radio,
        burst_loss=burst,
    )
    if candidate is None:
        codec = decoder = None
    else:
        codec = IntegerLinearSketchCodec(SketchSpec(
            component_count=candidate.component_count,
            node_count=protocol.node_count,
            maximum_depth=protocol.max_hops,
        ))
        if codec.wire_bytes != candidate.wire_payload_bytes:
            raise ValueError("candidate wire bytes differ from the codec")
        decoder = FixedSpatialSketchDecoder(build_fixed_geometry_basis(candidate, world), codec)
    environment = {
        "schema": "autorole.persistent-signed-spatial-environment.v1",
        "case_id": case.case_id,
        "case_roster": roster,
        "config_sha256": contract.config_sha256,
        "episode": episode.manifest(),
        "tree": tree.manifest(),
        "arm_independent": True,
    }
    runtime = SpatialRolloutRuntime(
        episode, tree, contract.config_sha256, codec=codec, decoder=decoder,
    )
    evaluator = SealedSpatialEvaluator(
        case=case,
        case_roster=roster,
        arm_name=arm_name,
        candidate=candidate,
        config_sha256=contract.config_sha256,
        episode=episode,
        task=task,
        tree=tree,
        decoder=decoder,
        environment=environment,
        actual_authorized=(
            contract.execution.admission_actual_authorized
            if roster == "admission"
            else contract.execution.tune_screen_actual_authorized
        ),
        static_reporters=None if static_reporters is None else tuple(static_reporters),
    )
    return runtime, evaluator


def dry_run_spatial_readiness(contract: SpatialSketchContract) -> dict[str, object]:
    """Validate only public geometry/topology; never materialize task outcomes."""

    require_loaded_spatial_sketch_contract(contract)
    rows = []
    physical = contract.document["physical"]
    assert isinstance(physical, dict)
    for roster, cases in (
        ("fit", contract.fit_cases),
        ("tune", contract.tune_cases),
        ("admission", contract.admission_cases),
    ):
        for case in cases:
            world = PhysicalWorld.generate(PhysicalWorldSpec(
                node_count=contract.protocol.node_count,
                layout_seed=case.layout_seed,
                extent_m=tuple(physical["extent_m"]),
                sensing_neighbors=int(physical["sensing_neighbors"]),
            ))
            graph = world.radio_graph(RadioGraphSpec(
                kind=str(physical["radio_graph_kind"]),
                seed=case.radio_seed,
                max_range_m=float(physical["radio_max_range_m"]),
                link_retention_probability=float(
                    physical["radio_link_retention_probability"]
                ),
            ))
            tree = build_rooted_tree(
                graph, root_node=0, max_depth=contract.protocol.max_hops
            )
            rows.append({
                "roster": roster,
                "case_id": case.case_id,
                "coordinate_sha256": world.coordinate_sha256,
                "graph_sha256": graph.graph_sha256,
                "tree_sha256": tree.tree_sha256,
                "maximum_tree_depth": tree.maximum_observed_depth,
                "task_fault_link_resource_transport_materialized": False,
            })
    result = {
        "schema": "autorole.persistent-signed-spatial-readiness.v1",
        "scientific_run": False,
        "writes_output": False,
        "contract": contract.manifest(),
        "cases": rows,
        "learner": False,
        "fresh_evaluation": False,
        "hardware": False,
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


__all__ = ["build_spatial_episode", "dry_run_spatial_readiness"]
