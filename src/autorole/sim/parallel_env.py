from __future__ import annotations

from copy import deepcopy
from typing import Callable, Dict, Protocol

import numpy as np

from autorole.data.synthetic import SensorGraphBatch, generate_synthetic_batch
from autorole.graph.mailbox import Mailbox
from autorole.graph.regimes import EpisodeTopology, TopologyRegime, topology_sha256
from autorole.graph.topology import Topology, build_topology
from autorole.sim.network_backend import InMemoryNetworkBackend, NetworkBackend
from autorole.sim.role_schedule import ACTION_NAMES, DutyCycleScheduler


class HardwareCostModel(Protocol):
    def __call__(self, action: dict) -> float: ...


def zero_hardware_cost(_action: dict) -> float:
    return 0.0


class AutoRoleParallelEnv:
    """Dependency-light PettingZoo-style parallel environment.

    Policy actions are local message/task outputs. Global targets, coordinates and physical
    topology stay in the environment/critic side and are not included in actor observations.
    """

    metadata = {"name": "autorole_parallel_v0", "is_parallelizable": True}

    def __init__(
        self,
        cfg: Dict,
        *,
        batch_factory: Callable[[Dict, int], SensorGraphBatch] | None = None,
        physical_topology: Topology | None = None,
        communication_topology: Topology | None = None,
        policy_topology_regime: TopologyRegime | None = None,
        topology_split: str = "train",
        network_factory: Callable[[Topology, int], NetworkBackend] | None = None,
        hardware_cost_model: HardwareCostModel = zero_hardware_cost,
    ):
        if communication_topology is not None and policy_topology_regime is not None:
            raise ValueError(
                "provide either a static communication topology or a policy topology regime"
            )
        if topology_split not in {"train", "val", "test"}:
            raise ValueError("topology_split must be train, val, or test")
        self.cfg = deepcopy(cfg)
        self.batch_factory = batch_factory or (lambda config, seed: generate_synthetic_batch(config, rng=seed))
        self._physical_topology = physical_topology
        self._communication_topology = communication_topology
        self.policy_topology_regime = policy_topology_regime
        self.topology_split = topology_split
        self.network_factory = network_factory or (
            lambda topology, seed: InMemoryNetworkBackend(topology, seed=seed)
        )
        self.hardware_cost_model = hardware_cost_model
        self.task_abstain_penalty = float(
            self.cfg.get("environment", {}).get("task_abstain_penalty", 1.0)
        )
        if self.task_abstain_penalty < 0:
            raise ValueError("environment.task_abstain_penalty must be non-negative")
        self.possible_agents = [f"node_{index}" for index in range(int(cfg["data"]["num_nodes"]))]
        self.agents: list[str] = []
        self.batch: SensorGraphBatch | None = None
        self.physical_topology: Topology | None = None
        self.communication_topology: Topology | None = None
        self.policy_topology_selection: EpisodeTopology | None = None
        self.physical_topology_hash: str | None = None
        self.policy_topology_hash: str | None = None
        self.physical_topology_manifest: dict | None = None
        self.policy_topology_manifest: dict | None = None
        self.network: NetworkBackend | None = None
        self.mailbox: Mailbox | None = None
        self.step_index = 0
        self.role_scheduler = DutyCycleScheduler(len(self.possible_agents))
        self._sensor_active = np.ones(len(self.possible_agents), dtype=bool)
        self._cached_messages: np.ndarray | None = None
        self._cached_predictions = np.zeros(len(self.possible_agents), dtype=np.float32)
        self._previous_role_gates: np.ndarray | None = None
        self._disconnected_nodes: set[int] = set()
        self._recovery_pending = np.zeros(len(self.possible_agents), dtype=bool)

    def _default_topology(self) -> Topology:
        assert self.batch is not None
        graph = self.cfg["graph"]
        return build_topology(
            self.batch.positions,
            graph["neighbor_strategy"],
            int(graph["max_neighbors"]),
            float(graph["radius_m"]),
        )

    def _validate_episode_topology(self, topology: Topology, *, role: str) -> None:
        expected = len(self.possible_agents)
        if topology.num_nodes != expected:
            raise ValueError(
                f"{role} topology has {topology.num_nodes} nodes; expected {expected}"
            )

    def reset(self, seed: int | None = None, options: dict | None = None):
        del options
        seed = int(self.cfg.get("seed", 0) if seed is None else seed)
        self.batch = self.batch_factory(self.cfg, seed)
        self.physical_topology = self._physical_topology or self._default_topology()
        self._validate_episode_topology(self.physical_topology, role="physical")
        self.policy_topology_selection = None
        if self.policy_topology_regime is not None:
            self.policy_topology_selection = self.policy_topology_regime.sample(
                seed, split=self.topology_split
            )
            self.communication_topology = self.policy_topology_selection.topology
        else:
            self.communication_topology = self._communication_topology or self.physical_topology
        self._validate_episode_topology(self.communication_topology, role="policy")
        self.physical_topology_hash = topology_sha256(self.physical_topology)
        self.policy_topology_hash = topology_sha256(self.communication_topology)
        physical_source = (
            "provided_static"
            if self._physical_topology is not None
            else "derived_from_batch_positions"
        )
        self.physical_topology_manifest = {
            "schema": "autorole.environment-topology.v1",
            "role": "physical",
            "source": physical_source,
            "graph_hash": self.physical_topology_hash,
        }
        if self.policy_topology_selection is not None:
            self.policy_topology_manifest = self.policy_topology_selection.manifest()
            self.policy_topology_manifest["role"] = "policy_communication"
        else:
            policy_source = (
                "provided_static"
                if self._communication_topology is not None
                else "inherits_physical"
            )
            self.policy_topology_manifest = {
                "schema": "autorole.environment-topology.v1",
                "role": "policy_communication",
                "source": policy_source,
                "graph_hash": self.policy_topology_hash,
            }
        self.network = self.network_factory(self.communication_topology, seed)
        graph_slots = int(self.cfg["graph"]["max_neighbors"])
        mailbox_slots = int(
            self.cfg.get("hardware", {}).get("max_mailbox_neighbors", graph_slots)
        )
        if mailbox_slots <= 0:
            raise ValueError("hardware.max_mailbox_neighbors must be positive")
        active_degree = np.sum(self.communication_topology.neighbors >= 0, axis=1)
        if active_degree.size and int(active_degree.max()) > mailbox_slots:
            raise ValueError(
                "policy topology degree exceeds hardware.max_mailbox_neighbors"
            )
        self.mailbox = Mailbox(
            len(self.possible_agents),
            mailbox_slots,
            int(self.cfg["model"]["message_dim"]),
        )
        self.step_index = 0
        self.role_scheduler.reset()
        self._sensor_active.fill(True)
        self._cached_messages = np.zeros(
            (len(self.possible_agents), int(self.cfg["model"]["message_dim"])),
            dtype=np.float32,
        )
        self._cached_predictions.fill(0.0)
        self._previous_role_gates = None
        self._disconnected_nodes.clear()
        self._recovery_pending.fill(False)
        self.agents = self.possible_agents.copy()
        observations = self._observations()
        coordinate_provenance = getattr(
            self.batch, "coordinate_provenance", f"seeded_virtual:{seed}"
        )
        replay_info = dict(getattr(self.batch, "replay_info", {}))
        infos = {
            agent: {
                **replay_info,
                "coordinate_provenance": coordinate_provenance,
                "physical_degree": int(np.sum(self.physical_topology.neighbors[index] >= 0)),
                "communication_degree": int(np.sum(self.communication_topology.neighbors[index] >= 0)),
                "mailbox_slots": mailbox_slots,
                "physical_topology_hash": self.physical_topology_hash,
                "policy_topology_hash": self.policy_topology_hash,
                "physical_topology_manifest": deepcopy(self.physical_topology_manifest),
                "policy_topology_manifest": deepcopy(self.policy_topology_manifest),
            }
            for index, agent in enumerate(self.agents)
        }
        return observations, infos

    def _observations(self) -> dict[str, dict[str, np.ndarray]]:
        assert self.batch is not None and self.mailbox is not None
        snapshot = self.mailbox.snapshot()
        if self.step_index >= self.batch.x.shape[0]:
            return {}
        observations = {}
        for index, agent in enumerate(self.agents):
            sensor = self.batch.x[self.step_index, index].copy()
            sensor_mask = self.batch.mask[self.step_index, index].copy()
            if not self._sensor_active[index]:
                sensor.fill(0.0)
                sensor_mask.fill(0.0)
            observations[agent] = {
                "sensor": sensor,
                "sensor_mask": sensor_mask,
                "mailbox_message": snapshot.payload[index].copy(),
                "mailbox_valid": snapshot.valid[index].copy(),
                "mailbox_age": snapshot.age[index].copy(),
            }
        return observations

    def _mailbox_delivery(self, receiver: int, sender: int, payload: np.ndarray) -> None:
        assert self.mailbox is not None
        state = self.mailbox.state
        candidates = np.where(state.sender[receiver] == sender)[0]
        if candidates.size:
            slot = int(candidates[0])
        else:
            empty = np.where(state.valid[receiver] == 0)[0]
            slot = int(empty[0]) if empty.size else int(np.argmax(state.age[receiver]))
        state.payload[receiver, slot] = payload
        state.age[receiver, slot] = 0
        state.valid[receiver, slot] = 1
        state.sender[receiver, slot] = sender

    def step(self, actions: dict[str, dict]):
        if not self.agents:
            raise RuntimeError("step() called after episode end; call reset()")
        assert self.batch is not None and self.mailbox is not None and self.network is not None
        node_count = len(self.possible_agents)
        message_dim = int(self.cfg["model"]["message_dim"])
        assert self._cached_messages is not None
        role_gates = np.ones((node_count, len(ACTION_NAMES)), dtype=np.float32)
        parsed_messages = self._cached_messages.copy()
        parsed_tasks = self._cached_predictions.copy()
        role_update_events = np.zeros(node_count, dtype=np.int64)
        parsed_actions: dict[str, dict] = {}
        for index, agent in enumerate(self.possible_agents):
            action = actions.get(agent, {})
            parsed_actions[agent] = action
            message = np.asarray(
                action.get("message", self._cached_messages[index]), dtype=np.float32
            )
            if message.shape != (message_dim,):
                raise ValueError(f"{agent} message must have shape {(message_dim,)}")
            task = np.asarray(action.get("task", 0.0), dtype=np.float32).reshape(-1)
            gates = np.asarray(action.get("role_action", np.ones(len(ACTION_NAMES))), dtype=np.float32)
            if gates.shape != (len(ACTION_NAMES),):
                raise ValueError(f"{agent} role_action must have shape {(len(ACTION_NAMES),)}")
            role_gates[index] = gates
            parsed_messages[index] = message
            parsed_tasks[index] = float(task[0]) if task.size else 0.0
            role_update = np.asarray(
                action.get("role_update_event", 0), dtype=np.float32
            ).reshape(-1)
            if role_update.size != 1 or not np.isfinite(role_update[0]):
                raise ValueError(f"{agent} role_update_event must be one finite scalar")
            role_update_events[index] = int(bool(role_update[0]))

        execution = self.role_scheduler.step(role_gates)
        compute_active = execution.is_active("compute")
        self._cached_messages[compute_active] = parsed_messages[compute_active]
        self._cached_predictions[compute_active] = parsed_tasks[compute_active]
        payload_elements = np.ceil(execution.gate("message") * message_dim).astype(np.int64)
        send_mask = execution.is_active("message") & (payload_elements > 0)
        receive_mask = execution.is_active("communication")
        task_active = execution.is_active("task")
        predictions = np.where(task_active, self._cached_predictions, 0.0)
        self._sensor_active = execution.is_active("sensing").copy()
        self.mailbox.tick()
        attempted_hops = np.zeros(node_count, dtype=np.int64)
        for receiver in range(node_count):
            if not receive_mask[receiver]:
                continue
            for sender_raw in self.communication_topology.neighbors[receiver]:
                sender = int(sender_raw)
                if sender >= 0 and send_mask[sender]:
                    attempted_hops[sender] += 1
        self.network.send(
            self._cached_messages,
            self.step_index,
            send_mask=send_mask,
            receive_mask=receive_mask,
            payload_elements=payload_elements,
        )
        delivered_messages = self.network.deliver(self.step_index)
        received_messages = np.zeros(node_count, dtype=np.int64)
        received_payload_elements = np.zeros(node_count, dtype=np.int64)
        for message in delivered_messages:
            self._mailbox_delivery(message.receiver, message.sender, message.payload)
            received_messages[message.receiver] += 1
            received_payload_elements[message.receiver] += message.payload_elements

        role_switch_l1 = (
            np.zeros(node_count, dtype=np.float32)
            if self._previous_role_gates is None
            else np.abs(role_gates - self._previous_role_gates).sum(axis=1)
        )
        self._previous_role_gates = role_gates.copy()
        recovery_events = self._recovery_pending.astype(np.int64)
        costs = {}
        for index, agent in enumerate(self.possible_agents):
            cost_action = {
                **parsed_actions[agent],
                "role_gates": role_gates[index].copy(),
                "role_active": execution.active[index].copy(),
                "payload_elements": int(payload_elements[index]),
                "attempted_hops": int(attempted_hops[index]),
                "attempted_hop_payload_elements": int(
                    attempted_hops[index] * payload_elements[index]
                ),
                "received_messages": int(received_messages[index]),
                "received_payload_elements": int(received_payload_elements[index]),
                "role_update_event": int(role_update_events[index]),
                "role_switch_l1": float(role_switch_l1[index]),
                "fault_recovery_event": int(recovery_events[index]),
            }
            costs[agent] = float(self.hardware_cost_model(cost_action))
        self._recovery_pending.fill(False)

        target = self.batch.event_region[self.step_index]
        task_score_mask = np.asarray(
            getattr(
                self.batch,
                "task_score_mask",
                np.ones_like(target, dtype=bool),
            )[self.step_index]
            if hasattr(self.batch, "task_score_mask")
            else np.ones_like(target, dtype=bool),
            dtype=bool,
        )
        if task_score_mask.shape != target.shape:
            raise ValueError("task_score_mask must have shape [time, nodes]")
        task_errors = np.where(
            task_score_mask,
            np.where(
                task_active,
                np.abs(predictions - target),
                self.task_abstain_penalty,
            ),
            0.0,
        )
        rewards = {
            agent: -float(task_errors[index]) - costs[agent]
            for index, agent in enumerate(self.possible_agents)
        }
        infos = {
            agent: {
                "hardware_cost": costs[agent],
                "target": float(target[index]),
                "task_output": float(predictions[index]),
                "task_active": bool(task_active[index]),
                "task_score_active": bool(task_score_mask[index]),
                "task_error": float(task_errors[index]),
                "role_gates": role_gates[index].copy(),
                "role_active": execution.active[index].copy(),
                "payload_elements": int(payload_elements[index]),
                "attempted_hops": int(attempted_hops[index]),
                "attempted_hop_payload_elements": int(
                    attempted_hops[index] * payload_elements[index]
                ),
                "received_messages": int(received_messages[index]),
                "received_payload_elements": int(received_payload_elements[index]),
                "role_update_event": int(role_update_events[index]),
                "role_switch_l1": float(role_switch_l1[index]),
                "fault_recovery_event": int(recovery_events[index]),
            }
            for index, agent in enumerate(self.possible_agents)
        }
        self.step_index += 1
        ended = self.step_index >= self.batch.x.shape[0]
        terminations = {agent: False for agent in self.possible_agents}
        truncations = {agent: ended for agent in self.possible_agents}
        if ended:
            self.agents = []
            observations = {}
        else:
            observations = self._observations()
        return observations, rewards, terminations, truncations, infos

    def disconnect(self, node: int) -> None:
        if self.network is None:
            raise RuntimeError("reset() must be called before injecting faults")
        index = int(node)
        if not 0 <= index < len(self.possible_agents):
            raise ValueError("disconnected node is outside the environment")
        self.network.disconnect(index)
        self._disconnected_nodes.add(index)

    def recover(self, node: int) -> None:
        if self.network is None:
            raise RuntimeError("reset() must be called before recovery")
        index = int(node)
        if not 0 <= index < len(self.possible_agents):
            raise ValueError("recovered node is outside the environment")
        self.network.recover(index)
        if index in self._disconnected_nodes:
            self._disconnected_nodes.remove(index)
            self._recovery_pending[index] = True


__all__ = ["AutoRoleParallelEnv", "HardwareCostModel", "zero_hardware_cost"]
