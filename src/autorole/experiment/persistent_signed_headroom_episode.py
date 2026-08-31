"""Arm-independent shared-world episode construction for signed headroom."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from autorole.experiment.persistent_signed_headroom_contract import (
    SeedCase,
    SignedHeadroomContract,
)
from autorole.experiment.persistent_signed_headroom_prediction import (
    FrozenSinkPrediction,
    _PredictionRegistry,
)
from autorole.sim.causal_physical_episode import CausalPhysicalEpisode
from autorole.sim.causal_physical_episode_types import (
    CausalEpisodeSpec,
    CausalEpisodeStepResult,
    CausalStepReceipt,
)
from autorole.sim.episode_types import (
    FastDecision,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
)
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
    SignedMultiEventTape,
    generate_signed_multi_event_tape,
)
from autorole.sim.persistent_resource_tape import (
    PersistentResourceSpec,
    generate_persistent_resource_tape,
)
from autorole.sim.physical_world import (
    PhysicalRadioGraph,
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphSpec,
)
from autorole.sim.resource_accounting import ResourceCostModel


@dataclass(frozen=True)
class TopologyPlan:
    """Public, arm-independent fixed routes and relay backbone."""

    graph_sha256: str
    sink_node: int
    paths_to_sink: tuple[tuple[int, ...], ...]
    relay_nodes: frozenset[int]
    maximum_hops: int

    def __post_init__(self) -> None:
        if len(self.graph_sha256) != 64:
            raise ValueError("graph_sha256 must be a SHA-256")
        if type(self.sink_node) is not int or self.sink_node < 0:
            raise ValueError("sink_node must be non-negative")
        if not self.paths_to_sink or self.sink_node >= len(self.paths_to_sink):
            raise ValueError("paths_to_sink does not contain the sink")
        if self.paths_to_sink[self.sink_node] != (self.sink_node,):
            raise ValueError("sink path must contain only the sink")
        for node, path in enumerate(self.paths_to_sink):
            if not path or path[0] != node or path[-1] != self.sink_node:
                raise ValueError("every fixed path must run from its node to the sink")
            if len(path) - 1 > self.maximum_hops:
                raise ValueError("a fixed path exceeds the frozen H limit")

    def path(self, node: int) -> tuple[int, ...]:
        if type(node) is not int or not 0 <= node < len(self.paths_to_sink):
            raise ValueError("node is outside the topology plan")
        return self.paths_to_sink[node]

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.persistent-signed-topology-plan.v1",
            "graph_sha256": self.graph_sha256,
            "sink_node": self.sink_node,
            "paths_to_sink": [list(path) for path in self.paths_to_sink],
            "relay_nodes": sorted(self.relay_nodes),
            "maximum_hops": self.maximum_hops,
        }


@dataclass(frozen=True)
class ReleasedSignedEvaluation:
    """Truth-bearing value released once, only after a complete rollout."""

    case_id: str
    task_tape: SignedMultiEventTape
    predictions: tuple[FrozenSinkPrediction, ...]
    message_replay_predictions: tuple[FrozenSinkPrediction, ...] | None
    results: tuple[CausalEpisodeStepResult, ...]
    environment_json: str
    environment_sha256: str

    def __post_init__(self) -> None:
        _validate_environment_binding(self.environment_json, self.environment_sha256)

    @property
    def environment_manifest(self) -> dict[str, object]:
        value = json.loads(self.environment_json)
        if not isinstance(value, dict):
            raise ValueError("sealed environment must be a JSON object")
        return value


@dataclass(frozen=True)
class EngineeringReleasedEvaluation:
    """Truth-bearing engineering value that no admission scorer accepts."""

    case_id: str
    task_tape: SignedMultiEventTape
    predictions: tuple[FrozenSinkPrediction, ...]
    message_replay_predictions: tuple[FrozenSinkPrediction, ...] | None
    results: tuple[CausalEpisodeStepResult, ...]
    environment_json: str
    environment_sha256: str

    def __post_init__(self) -> None:
        _validate_environment_binding(self.environment_json, self.environment_sha256)

    @property
    def environment_manifest(self) -> dict[str, object]:
        value = json.loads(self.environment_json)
        if not isinstance(value, dict):
            raise ValueError("sealed environment must be a JSON object")
        return value


def _validate_environment_binding(canonical: str, expected_sha256: str) -> None:
    if type(canonical) is not str or len(expected_sha256) != 64:
        raise ValueError("sealed environment binding is malformed")
    try:
        value = json.loads(canonical)
    except json.JSONDecodeError as error:
        raise ValueError("sealed environment is not valid JSON") from error
    if not isinstance(value, dict) or json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ) != canonical:
        raise ValueError("sealed environment must use canonical finite JSON")
    actual = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if actual != expected_sha256:
        raise ValueError("sealed environment SHA does not match its canonical JSON")


class SignedRolloutRuntime:
    """Truth-free rollout facade; never pass this object to a policy callback."""

    __slots__ = (
        "__consumer_issue_available", "__contract_config_sha256", "__episode",
        "__message_replay", "__predictions", "__pre", "topology",
    )

    def __init__(
        self,
        episode: CausalPhysicalEpisode,
        topology: TopologyPlan,
        predictions: _PredictionRegistry,
        message_replay: _PredictionRegistry,
        contract_config_sha256: str,
    ) -> None:
        if episode.graph.graph_sha256 != topology.graph_sha256:
            raise ValueError("episode and topology plan graphs differ")
        self.__episode = episode
        self.__predictions = predictions
        self.__message_replay = message_replay
        self.__contract_config_sha256 = contract_config_sha256
        self.__pre: tuple[PreSenseContext, ...] = ()
        self.__consumer_issue_available: bool | None = None
        self.topology = topology

    def require_contract_config(self, config_sha256: str) -> None:
        if config_sha256 != self.__contract_config_sha256:
            raise ValueError("runtime was built from a different frozen contract")

    @property
    def node_count(self) -> int:
        return self.__episode.node_count

    @property
    def steps(self) -> int:
        return self.__episode.steps

    @property
    def step(self) -> int:
        return self.__episode.step

    @property
    def phase(self) -> str:
        return self.__episode.phase

    def set_resource_states(
        self, states: tuple[ResourceState, ...], *, effective_step: int
    ) -> None:
        self.__episode.set_resource_states(states, effective_step=effective_step)

    def begin_step(self) -> tuple[PreSenseContext, ...]:
        self.__consumer_issue_available = None
        self.__pre = self.__episode.begin_step()
        return self.__pre

    def commit_power_intents(
        self, intents: tuple[PowerIntent, ...]
    ) -> tuple[PostSenseContext, ...]:
        posts = self.__episode.commit_power_intents(intents)
        sink = self.topology.sink_node
        pre = self.__pre[sink]
        post = posts[sink]
        self.__consumer_issue_available = bool(
            pre.action_mask.can_sense
            and "tiny" in pre.action_mask.compute_tiers
            and post.intent.sense
            and post.intent.compute_tier == "tiny"
            and post.observation.sample_requested
            and post.observation.current_sample_q7 is not None
        )
        return posts

    @property
    def consumer_issue_available(self) -> bool:
        if self.__episode.phase != "post_sense" or self.__consumer_issue_available is None:
            raise RuntimeError("consumer issue availability exists only at post-sense")
        return self.__consumer_issue_available

    def commit_fast_decisions(
        self, decisions: tuple[FastDecision, ...]
    ) -> CausalStepReceipt:
        step = self.__episode.step
        self.__predictions.require_step(step)
        if self.__message_replay.started:
            self.__message_replay.require_step(step)
        receipt = self.__episode.commit_fast_decisions(decisions)
        self.__predictions.mark_committed(step)
        if self.__message_replay.started:
            self.__message_replay.mark_committed(step)
        return receipt

    def freeze_prediction(self, values_q7: tuple[int, ...]) -> FrozenSinkPrediction:
        return self.__predictions.freeze_issued(
            values_q7,
            step=self.__episode.step,
            phase=self.__episode.phase,
            consumer_available=self.consumer_issue_available,
        )

    def freeze_unavailable_prediction(self) -> FrozenSinkPrediction:
        return self.__predictions.freeze_unavailable(
            step=self.__episode.step,
            phase=self.__episode.phase,
            consumer_available=self.consumer_issue_available,
        )

    def freeze_message_replay(self, values_q7: tuple[int, ...]) -> None:
        self.__message_replay.freeze_issued(
            values_q7, step=self.__episode.step, phase=self.__episode.phase,
            consumer_available=self.consumer_issue_available,
        )

    def freeze_unavailable_message_replay(self) -> None:
        self.__message_replay.freeze_unavailable(
            step=self.__episode.step, phase=self.__episode.phase,
            consumer_available=self.consumer_issue_available,
        )


class SealedSignedEvaluator:
    """Own task truth and evaluator receipts behind a completion/roster gate."""

    __slots__ = (
        "__actual_authorized", "__case_id", "__environment_json",
        "__environment_sha256", "__episode", "__predictions", "__released",
        "__message_replay", "__task_tape",
    )

    def __init__(
        self,
        case_id: str,
        episode: CausalPhysicalEpisode,
        task_tape: SignedMultiEventTape,
        environment_manifest: dict[str, object],
        predictions: _PredictionRegistry,
        message_replay: _PredictionRegistry,
        actual_authorized: bool,
    ) -> None:
        self.__case_id = case_id
        self.__episode = episode
        self.__task_tape = task_tape
        self.__environment_json = json.dumps(
            environment_manifest,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.__environment_sha256 = hashlib.sha256(
            self.__environment_json.encode("utf-8")
        ).hexdigest()
        self.__predictions = predictions
        self.__message_replay = message_replay
        self.__actual_authorized = actual_authorized
        self.__released = False

    def readiness_manifest(self) -> dict[str, object]:
        """Hash-only construction evidence; contains no tape values or seeds."""

        environment = json.loads(self.__environment_json)
        episode = environment["episode"]
        assert isinstance(episode, dict)
        return {
            "case_id": self.__case_id,
            "coordinate_sha256": episode["coordinate_sha256"],
            "graph_sha256": episode["graph_sha256"],
            "task_tape_sha256": episode["task_tape_sha256"],
            "fault_tape_sha256": episode["fault_tape_sha256"],
            "link_tape_sha256": episode["link_tape_sha256"],
            "resource_tape_sha256": episode["resource_tape_sha256"],
        }

    def require_contract_config(self, config_sha256: str) -> None:
        environment = json.loads(self.__environment_json)
        if environment.get("config_sha256") != config_sha256:
            raise ValueError("evaluator was built from a different frozen contract")

    def release_after_complete(self) -> ReleasedSignedEvaluation:
        if not self.__actual_authorized:
            raise RuntimeError("scientific evaluator release requires reviewer GO authority")
        return self.__release(ReleasedSignedEvaluation)

    def release_for_engineering_smoke(self) -> EngineeringReleasedEvaluation:
        return self.__release(EngineeringReleasedEvaluation)

    def __release(self, result_type):
        if self.__released:
            raise RuntimeError("sealed evaluator was already consumed")
        if self.__episode.phase != "complete":
            raise RuntimeError("evaluator truth remains sealed until episode completion")
        rows = self.__predictions.complete()
        message_replay = self.__message_replay.complete_if_started()
        results = self.__episode.take_evaluator_results()
        self.__released = True
        return result_type(
            case_id=self.__case_id,
            task_tape=self.__task_tape,
            predictions=rows,
            message_replay_predictions=message_replay,
            results=results,
            environment_json=self.__environment_json,
            environment_sha256=self.__environment_sha256,
        )


def _shortest_path(
    graph: PhysicalRadioGraph, source: int, sink: int
) -> tuple[int, ...]:
    adjacency = [set() for _ in range(graph.world_spec.node_count)]
    for left, right, _ in graph.directed_link_distances_m:
        adjacency[left].add(right)
    parents: dict[int, int | None] = {source: None}
    queue = [source]
    offset = 0
    while offset < len(queue) and sink not in parents:
        node = queue[offset]
        offset += 1
        for neighbor in sorted(adjacency[node]):
            if neighbor not in parents:
                parents[neighbor] = node
                queue.append(neighbor)
    if sink not in parents:
        raise ValueError(f"node {source} has no physical route to sink {sink}")
    reverse = [sink]
    while reverse[-1] != source:
        parent = parents[reverse[-1]]
        if parent is None:
            raise RuntimeError("shortest-path parent chain ended early")
        reverse.append(parent)
    return tuple(reversed(reverse))


def topology_plan(
    graph: PhysicalRadioGraph, *, sink_node: int, max_hops: int
) -> TopologyPlan:
    if not isinstance(graph, PhysicalRadioGraph):
        raise TypeError("graph must be PhysicalRadioGraph")
    paths = tuple(
        _shortest_path(graph, node, sink_node)
        for node in range(graph.world_spec.node_count)
    )
    relays = frozenset(
        relay for path in paths for relay in path[1:-1]
    )
    return TopologyPlan(
        graph_sha256=graph.graph_sha256,
        sink_node=sink_node,
        paths_to_sink=paths,
        relay_nodes=relays,
        maximum_hops=max_hops,
    )


def _initial_resource_state(contract: SignedHeadroomContract) -> ResourceState:
    protocol = contract.protocol
    listen = protocol.cadence_steps * protocol.listen_window_us
    return ResourceState(
        sensing_budget=protocol.cadence_steps,
        compute_budget_units=512,
        listen_budget_us=listen,
        tx_budget_bytes=512,
        relay_budget_logical_byte_hops=511,
        max_payload_bytes=protocol.task_payload_bytes,
        max_hops=protocol.max_hops,
    )


def build_signed_episode(
    contract: SignedHeadroomContract, case: SeedCase
) -> tuple[SignedRolloutRuntime, SealedSignedEvaluator]:
    """Build one arm-independent environment without executing an action."""

    if not isinstance(contract, SignedHeadroomContract):
        raise TypeError("contract must be SignedHeadroomContract")
    if not isinstance(case, SeedCase) or case not in contract.fit_cases + contract.admission_cases:
        raise ValueError("case must belong to the frozen fit or admission roster")
    document = contract.document
    physical = document["physical"]
    transport = document["transport"]
    costs = document["resource_cost"]
    assert isinstance(physical, dict) and isinstance(transport, dict) and isinstance(costs, dict)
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
        link_retention_probability=float(
            physical["radio_link_retention_probability"]
        ),
    ))
    plan = topology_plan(
        graph, sink_node=protocol.sink_node, max_hops=protocol.max_hops
    )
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
        cadence_steps=protocol.cadence_steps,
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
    cost_model = ResourceCostModel(**costs)
    initial = _initial_resource_state(contract)
    episode = CausalPhysicalEpisode(
        world,
        graph,
        task,
        fault,
        link,
        resource,
        tuple(initial for _ in range(protocol.node_count)),
        transport_seed=case.transport_seed,
        spec=CausalEpisodeSpec(
            step_duration_us=protocol.step_duration_us,
            ack_delay_steps=protocol.ack_delay_steps,
        ),
        cost_model=cost_model,
        radio=radio,
        burst_loss=burst,
    )
    roster = "fit" if case in contract.fit_cases else "admission"
    environment = {
        "schema": "autorole.persistent-signed-environment.v1",
        "case_id": case.case_id,
        "case_roster": roster,
        "config_sha256": contract.config_sha256,
        "episode": episode.manifest(),
        "topology": plan.manifest(),
        "arm_independent": True,
    }
    predictions = _PredictionRegistry(protocol.node_count, protocol.steps)
    message_replay = _PredictionRegistry(protocol.node_count, protocol.steps)
    return (
        SignedRolloutRuntime(
            episode, plan, predictions, message_replay, contract.config_sha256
        ),
        SealedSignedEvaluator(
            case.case_id,
            episode,
            task,
            environment,
            predictions,
            message_replay,
            contract.execution.actual_authorized,
        ),
    )


def dry_run_readiness(contract: SignedHeadroomContract) -> dict[str, object]:
    rows = []
    for roster, cases in (
        ("fit", contract.fit_cases), ("admission", contract.admission_cases)
    ):
        for case in cases:
            runtime, evaluator = build_signed_episode(contract, case)
            rows.append({
                "roster": roster,
                **evaluator.readiness_manifest(),
                "maximum_path_hops": max(
                    len(path) - 1 for path in runtime.topology.paths_to_sink
                ),
            })
    result = {
        "schema": "autorole.persistent-signed-headroom-readiness.v1",
        "scientific_run": False,
        "contract": contract.manifest(),
        "cases": rows,
        "fit_admission_seed_disjoint": True,
        "fresh_evaluation_present": False,
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


__all__ = [
    "EngineeringReleasedEvaluation", "FrozenSinkPrediction",
    "ReleasedSignedEvaluation", "SealedSignedEvaluator",
    "SignedRolloutRuntime", "TopologyPlan", "build_signed_episode",
    "dry_run_readiness", "topology_plan",
]
