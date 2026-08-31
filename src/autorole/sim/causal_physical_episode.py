"""Atomic causal episode seam for persistent shared-world tasks.

The seam enforces one all-node pre-sense cut, one all-node post-sense cut, and
one canonical routed transport batch per step.  Task truth is read only after a
node has committed paid sensing.  Messages and hop feedback become visible no
earlier than a later step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Sequence

from autorole.sim.causal_physical_episode_types import (
    CausalEpisodeSpec,
    CausalEpisodeStepResult,
    CausalStepReceipt,
    EpisodeNodeLedger,
)
from autorole.sim.causal_physical_episode_planning import plan_routed_requests
from autorole.sim.episode_types import (
    CausalHopFeedback,
    CausalMessage,
    FastDecision,
    FastDecisionReservation,
    FaultState,
    PostSenseContext,
    PowerIntent,
    PreSenseContext,
    ResourceState,
    validate_power_intent,
)
from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.persistent_fault_tapes import (
    PersistentFaultTape,
    apply_faulted_sample_q7,
    episode_fault_state_at,
)
from autorole.sim.persistent_link_tapes import (
    PersistentLinkAvailabilityTape,
    directed_link_availability_at,
    validate_link_tape_graph,
)
from autorole.sim.persistent_physical_tasks import EventRegionTape, SignedMultiEventTape
from autorole.sim.persistent_resource_tape import PersistentResourceTape
from autorole.sim.physical_world import PhysicalRadioGraph, PhysicalWorld
from autorole.sim.resource_accounting import (
    LogicalRelayWork,
    ResourceCostModel,
)
from autorole.sim.resource_control import ResourceController
from autorole.sim.routed_event_transport import RoutedEventTransport
from autorole.sim.routed_event_transport_types import (
    NodeRadioState,
    SemanticPacketKey,
    SenderFeedback,
)


EpisodePhase = Literal["ready", "pre_sense", "post_sense", "invalid", "complete"]
PersistentTaskTape = SignedMultiEventTape | EventRegionTape


@dataclass(frozen=True)
class _PendingMailbox:
    key: SemanticPacketKey
    payload: bytes
    available_step: int


class CausalPhysicalEpisode:
    """Join immutable task/fault/resource tapes to resource-gated transport."""

    def __init__(
        self,
        world: PhysicalWorld,
        graph: PhysicalRadioGraph,
        task_tape: PersistentTaskTape,
        fault_tape: PersistentFaultTape,
        link_tape: PersistentLinkAvailabilityTape,
        resource_tape: PersistentResourceTape,
        resource_states: Sequence[ResourceState],
        *,
        transport_seed: int,
        spec: CausalEpisodeSpec | None = None,
        cost_model: ResourceCostModel | None = None,
        radio: RadioProfile | None = None,
        burst_loss: BurstLossConfig | None = None,
    ) -> None:
        self.world = world
        self.graph = graph
        self._task_tape = task_tape
        self._fault_tape = fault_tape
        self._link_tape = link_tape
        self._resource_tape = resource_tape
        self.spec = CausalEpisodeSpec() if spec is None else spec
        self.cost_model = ResourceCostModel() if cost_model is None else cost_model
        self.radio = RadioProfile() if radio is None else radio
        self.burst_loss = BurstLossConfig() if burst_loss is None else burst_loss
        if not isinstance(self.spec, CausalEpisodeSpec):
            raise TypeError("spec must be CausalEpisodeSpec")
        if not isinstance(self.cost_model, ResourceCostModel):
            raise TypeError("cost_model must be ResourceCostModel")
        if not isinstance(self.radio, RadioProfile):
            raise TypeError("radio must be RadioProfile")
        if not isinstance(self.burst_loss, BurstLossConfig):
            raise TypeError("burst_loss must be BurstLossConfig")
        self.radio.validate()
        self.burst_loss.validate()
        if type(transport_seed) is not int or transport_seed < 0:
            raise ValueError("transport_seed must be a non-negative integer")
        self.transport_seed = transport_seed
        self._initial_states = tuple(resource_states)
        self._validate_bindings()
        self._build_runtime()

    @property
    def node_count(self) -> int:
        return self.world.spec.node_count

    @property
    def steps(self) -> int:
        return self._task_tape.spec.steps

    @property
    def step(self) -> int:
        return self._step

    @property
    def phase(self) -> EpisodePhase:
        return self._phase

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "autorole.causal-physical-episode.v1",
            "physical_semantics": "shared_world_v1",
            "task_kind": self._task_kind,
            "task_tape_sha256": self._task_tape.tape_sha256,
            "fault_tape_sha256": self._fault_tape.tape_sha256,
            "link_tape_sha256": self._link_tape.tape_sha256,
            "resource_tape_sha256": self._resource_tape.tape_sha256,
            "coordinate_sha256": self.world.coordinate_sha256,
            "graph_sha256": self.graph.graph_sha256,
            "transport_seed": self.transport_seed,
            "spec": asdict(self.spec),
            "initial_resource_states": [
                asdict(state) for state in self._initial_states
            ],
            "resource_cost_model": asdict(self.cost_model),
            "radio_profile": asdict(self.radio),
            "burst_loss": asdict(self.burst_loss),
            "resource_credit_boundary": (
                "logical_action_credit_not_physical_energy; retry_frame_ack_rx_work_"
                "is_reported_only_in_transport_ledger"
            ),
            "message_visibility": "delivery_step_plus_one_or_later",
        }

    def reset(self) -> None:
        """Reset the complete runtime after completion or terminal invalidation."""

        if self._phase == "complete":
            if self._evaluator_results and not self._evaluation_taken:
                raise RuntimeError(
                    "take evaluator results before resetting a complete episode"
                )
        elif self._phase != "invalid":
            raise RuntimeError("reset is allowed only after completion or invalidation")
        self._build_runtime()

    def set_resource_states(
        self, states: Sequence[ResourceState], *, effective_step: int
    ) -> None:
        self._require_phase("ready")
        values = tuple(states)
        if len(values) != self.node_count or any(
            not isinstance(value, ResourceState) for value in values
        ):
            raise ValueError("states must contain one ResourceState per node")
        if effective_step != self._step:
            raise ValueError("effective_step must equal the next episode step")
        if effective_step % self._resource_tape.spec.cadence_steps:
            raise ValueError("resource state can change only at a cadence boundary")
        for controller, state in zip(self._controllers, values):
            controller.set_resource_state(state, effective_step=effective_step)

    def begin_step(self) -> tuple[PreSenseContext, ...]:
        """Expose one all-node pre-sense cut with only causally released state."""

        self._require_phase("ready")
        if self._step >= self.steps:
            self._phase = "complete"
            raise RuntimeError("episode is complete")
        contexts: list[PreSenseContext] = []
        faults: list[FaultState] = []
        try:
            for node, controller in enumerate(self._controllers):
                fault = episode_fault_state_at(self._step, node, self._fault_tape)
                faults.append(fault)
                feedback, messages = self._causal_inbox(node, fault)
                contexts.append(controller.begin_step(
                    self._step,
                    fault_state=fault,
                    hop_feedback=feedback,
                    messages=messages,
                ))
        except Exception:
            self._phase = "invalid"
            raise
        self._faults = tuple(faults)
        self._pre = tuple(contexts)
        self._phase = "pre_sense"
        return self._pre

    def commit_power_intents(
        self, intents: Sequence[PowerIntent]
    ) -> tuple[PostSenseContext, ...]:
        """Commit all node power intents before returning any current sample."""

        self._require_phase("pre_sense")
        values = tuple(intents)
        if len(values) != self.node_count:
            self._invalidate("one PowerIntent is required for every node")
        try:
            for controller, intent, context in zip(
                self._controllers, values, self._pre
            ):
                validate_power_intent(intent, context.action_mask)
                controller.preflight_power_intent(intent)
            posts: list[PostSenseContext] = []
            task_values = self._task_values_q7
            for node, (controller, intent, fault) in enumerate(
                zip(self._controllers, values, self._faults)
            ):
                sample = None
                if intent.sense and fault.node_available:
                    sample = apply_faulted_sample_q7(
                        int(task_values[self._step, node]),
                        self._step,
                        node,
                        self._fault_tape,
                    )
                posts.append(
                    controller.apply_power_intent(intent, current_sample_q7=sample)
                )
        except Exception:
            self._phase = "invalid"
            raise
        self._intents = values
        self._post = tuple(posts)
        self._phase = "post_sense"
        return self._post

    def commit_fast_decisions(
        self, decisions: Sequence[FastDecision]
    ) -> CausalStepReceipt:
        """Commit one step and return no transport, fault, or harvest outcome."""

        self._require_phase("post_sense")
        values = tuple(decisions)
        if len(values) != self.node_count:
            self._invalidate("one FastDecision is required for every node")
        reservations: list[FastDecisionReservation] = []
        try:
            requests, planned = plan_routed_requests(
                step=self._step,
                node_count=self.node_count,
                decisions=values,
                post_sense=self._post,
                intents=self._intents,
                controllers=self._controllers,
                transport=self._transport,
                cost_model=self.cost_model,
            )
            for node, controller in enumerate(self._controllers):
                reservations.append(controller.prepare_fast_decision(
                    values[node], LogicalRelayWork(planned[node])
                ))
            start = self._step * self.spec.step_duration_us
            batch = self._transport.execute_batch(
                requests,
                step=self._step,
                radio_states=self._radio_states(),
                start_time_us=start,
                deadline_us=start + self.spec.step_duration_us,
                link_availability=directed_link_availability_at(
                    self._step, self._link_tape, self.graph
                ),
            )
            resource_results = []
            for node, controller in enumerate(self._controllers):
                resource_results.append(controller.settle_step(
                    reservations[node], batch.logical_work_for(node)
                ))
            harvest = tuple(
                int(value)
                for value in self._resource_tape.harvest_after_step(self._step)
            )
            for node, controller in enumerate(self._controllers):
                controller.credit_battery(harvest[node], effective_step=self._step + 1)
            self._cache_deliveries(batch)
            ledgers = tuple(
                EpisodeNodeLedger(
                    node=node,
                    requested_resource=resource_results[node].accounting.requested,
                    realized_resource=resource_results[node].accounting.realized,
                    reserved_logical=reservations[node].reserved_work,
                    realized_logical=batch.logical_work_for(node),
                    transport=batch.work_for(node),
                )
                for node in range(self.node_count)
            )
            result = CausalEpisodeStepResult(
                step=self._step,
                pre_sense=self._pre,
                post_sense=self._post,
                reservations=tuple(reservations),
                resources=tuple(resource_results),
                batch=batch,
                node_ledgers=ledgers,
                harvest_after_step=harvest,
            )
            receipt = CausalStepReceipt(
                step=self._step,
                next_step=self._step + 1,
                episode_complete=self._step + 1 == self.steps,
            )
        except Exception:
            self._phase = "invalid"
            self._abort_reservations(reservations)
            raise
        self._step += 1
        self._evaluator_results.append(result)
        self._phase = "complete" if receipt.episode_complete else "ready"
        return receipt

    def take_evaluator_results(self) -> tuple[CausalEpisodeStepResult, ...]:
        """Release hidden outcomes only after every actor decision has committed."""

        if self._phase != "complete":
            raise RuntimeError("evaluator results remain sealed until episode completion")
        if self._evaluation_taken:
            raise RuntimeError("evaluator results were already consumed")
        if len(self._evaluator_results) != self.steps:
            raise RuntimeError("evaluator result roster is incomplete")
        rows = tuple(self._evaluator_results)
        self._evaluator_results.clear()
        self._evaluation_taken = True
        return rows

    def _validate_bindings(self) -> None:
        if not isinstance(self.world, PhysicalWorld):
            raise TypeError("world must be PhysicalWorld")
        if not isinstance(self.graph, PhysicalRadioGraph):
            raise TypeError("graph must be PhysicalRadioGraph")
        if not isinstance(self._task_tape, (SignedMultiEventTape, EventRegionTape)):
            raise TypeError("task_tape must be a persistent physical task tape")
        if not isinstance(self._fault_tape, PersistentFaultTape):
            raise TypeError("fault_tape must be PersistentFaultTape")
        if not isinstance(self._resource_tape, PersistentResourceTape):
            raise TypeError("resource_tape must be PersistentResourceTape")
        if not isinstance(self._link_tape, PersistentLinkAvailabilityTape):
            raise TypeError("link_tape must be PersistentLinkAvailabilityTape")
        node_count = self.world.spec.node_count
        coordinate = self.world.coordinate_sha256
        if (
            self.graph.world_spec != self.world.spec
            or self.graph.coordinate_sha256 != coordinate
        ):
            raise ValueError("radio graph is not bound to the supplied physical world")
        validate_link_tape_graph(self._link_tape, self.graph)
        steps = self._task_tape.spec.steps
        task_values = self._values_for_task(self._task_tape)
        if task_values.shape != (steps, node_count):
            raise ValueError("task tape shape does not match the physical world")
        if any(value != coordinate for value in (
            self._task_tape.coordinate_sha256,
            self._fault_tape.coordinate_sha256,
            self._resource_tape.coordinate_sha256,
            self._link_tape.coordinate_sha256,
        )):
            raise ValueError("episode tapes do not share one coordinate hash")
        if (
            self._fault_tape.spec.steps != steps
            or self._resource_tape.spec.steps != steps
            or self._link_tape.spec.steps != steps
            or self._fault_tape.sensor_fault.shape[1] != node_count
            or self._resource_tape.node_count != node_count
        ):
            raise ValueError("episode tapes disagree on steps or node count")
        if not 8 <= self._resource_tape.spec.cadence_steps <= 16:
            raise ValueError("shared causal tasks require a slow cadence in [8, 16]")
        if len(self._initial_states) != node_count or any(
            not isinstance(state, ResourceState) for state in self._initial_states
        ):
            raise ValueError("resource_states must contain one state per node")

    def _build_runtime(self) -> None:
        self._transport = RoutedEventTransport(
            self.graph,
            transport_seed=self.transport_seed,
            radio=self.radio,
            burst_loss=self.burst_loss,
            ack_delay_steps=self.spec.ack_delay_steps,
        )
        resource_spec = self._resource_tape.spec
        self._controllers = tuple(
            ResourceController(
                node,
                self._initial_states[node],
                cadence_steps=resource_spec.cadence_steps,
                battery_units=resource_spec.initial_battery_units,
                battery_capacity_units=resource_spec.battery_capacity_units,
                maximum_step_listen_us=self.spec.step_duration_us,
                cost_model=self.cost_model,
            )
            for node in range(self.node_count)
        )
        self._task_values_q7 = self._values_for_task(self._task_tape)
        self._task_kind = (
            "signed_reconstruction"
            if isinstance(self._task_tape, SignedMultiEventTape)
            else "event_region"
        )
        self._mailbox: list[_PendingMailbox] = []
        self._step = 0
        self._phase: EpisodePhase = "ready"
        self._faults: tuple[FaultState, ...] = ()
        self._pre: tuple[PreSenseContext, ...] = ()
        self._post: tuple[PostSenseContext, ...] = ()
        self._intents: tuple[PowerIntent, ...] = ()
        self._evaluator_results: list[CausalEpisodeStepResult] = []
        self._evaluation_taken = False

    @staticmethod
    def _values_for_task(task: PersistentTaskTape):
        return task.values_q7 if isinstance(task, SignedMultiEventTape) else task.signal_q7

    def _causal_inbox(
        self, node: int, fault: FaultState
    ) -> tuple[tuple[CausalHopFeedback, ...], tuple[CausalMessage, ...]]:
        if not fault.node_available:
            self._transport.discard_sender_feedback(node=node)
            self._mailbox = [row for row in self._mailbox if row.key.dst != node]
            return (), ()
        feedback = tuple(
            self._convert_feedback(row)
            for row in self._transport.pop_sender_feedback(step=self._step, node=node)
        )
        ready = tuple(
            row for row in self._mailbox
            if row.key.dst == node and row.available_step <= self._step
        )
        self._mailbox = [
            row for row in self._mailbox
            if not (row.key.dst == node and row.available_step <= self._step)
        ]
        messages = tuple(
            CausalMessage(
                packet_step=row.key.step,
                semantic_slot=row.key.semantic_slot,
                packet_class=row.key.packet_class,
                sender=row.key.src,
                receiver=row.key.dst,
                available_step=row.available_step,
                age_steps=self._step - row.available_step,
                payload=row.payload,
            )
            for row in ready
        )
        return feedback, messages

    def _convert_feedback(self, row: SenderFeedback) -> CausalHopFeedback:
        return CausalHopFeedback(
            packet_step=row.key.step,
            semantic_slot=row.key.semantic_slot,
            packet_class=row.key.packet_class,
            src=row.key.src,
            dst=row.key.dst,
            node=row.node,
            next_hop=row.next_hop,
            path_hop=row.path_hop,
            acknowledged=row.acknowledged,
            available_step=row.available_step,
            age_steps=self._step - row.available_step,
        )

    def _radio_states(self) -> tuple[NodeRadioState, ...]:
        rows = []
        for intent, fault in zip(self._intents, self._faults):
            radio_on = intent.radio_on and fault.node_available and fault.radio_available
            listen_us = intent.listen_us if radio_on else 0
            rows.append(NodeRadioState(
                awake=radio_on,
                listening=listen_us > 0,
                relay=(
                    radio_on
                    and intent.relay_ready
                    and fault.compute_available
                ),
                listen_window_us=listen_us,
            ))
        return tuple(rows)

    def _cache_deliveries(self, batch) -> None:
        self._mailbox.extend(
            _PendingMailbox(delivery.key, delivery.payload, self._step + 1)
            for delivery in batch.deliveries
        )
        self._mailbox.sort(
            key=lambda row: (row.available_step, row.key.dst, row.key)
        )

    def _abort_reservations(
        self, reservations: Sequence[FastDecisionReservation]
    ) -> None:
        for reservation in reservations:
            try:
                self._controllers[reservation.node_id].abort_step(reservation)
            except (RuntimeError, ValueError):
                pass

    def _invalidate(self, message: str) -> None:
        self._phase = "invalid"
        raise ValueError(message)

    def _require_phase(self, expected: EpisodePhase) -> None:
        if self._phase == "invalid":
            raise RuntimeError("episode is terminal-invalid; call reset before reuse")
        if self._phase != expected:
            raise RuntimeError(f"episode is not at the {expected} causal cut")


__all__ = [
    "CausalEpisodeSpec",
    "CausalEpisodeStepResult",
    "CausalPhysicalEpisode",
    "EpisodeNodeLedger",
]
