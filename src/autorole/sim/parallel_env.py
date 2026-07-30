from __future__ import annotations

from copy import deepcopy
from typing import Callable, Dict, Protocol

import numpy as np

from autorole.data.synthetic import SensorGraphBatch, generate_synthetic_batch
from autorole.graph.mailbox import Mailbox
from autorole.graph.topology import Topology, build_topology
from autorole.sim.network_backend import InMemoryNetworkBackend, NetworkBackend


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
        network_factory: Callable[[Topology, int], NetworkBackend] | None = None,
        hardware_cost_model: HardwareCostModel = zero_hardware_cost,
    ):
        self.cfg = deepcopy(cfg)
        self.batch_factory = batch_factory or (lambda config, seed: generate_synthetic_batch(config, rng=seed))
        self._physical_topology = physical_topology
        self._communication_topology = communication_topology
        self.network_factory = network_factory or (
            lambda topology, seed: InMemoryNetworkBackend(topology, seed=seed)
        )
        self.hardware_cost_model = hardware_cost_model
        self.possible_agents = [f"node_{index}" for index in range(int(cfg["data"]["num_nodes"]))]
        self.agents: list[str] = []
        self.batch: SensorGraphBatch | None = None
        self.physical_topology: Topology | None = None
        self.communication_topology: Topology | None = None
        self.network: NetworkBackend | None = None
        self.mailbox: Mailbox | None = None
        self.step_index = 0

    def _default_topology(self) -> Topology:
        assert self.batch is not None
        graph = self.cfg["graph"]
        return build_topology(
            self.batch.positions,
            graph["neighbor_strategy"],
            int(graph["max_neighbors"]),
            float(graph["radius_m"]),
        )

    def reset(self, seed: int | None = None, options: dict | None = None):
        del options
        seed = int(self.cfg.get("seed", 0) if seed is None else seed)
        self.batch = self.batch_factory(self.cfg, seed)
        self.physical_topology = self._physical_topology or self._default_topology()
        self.communication_topology = self._communication_topology or self.physical_topology
        self.network = self.network_factory(self.communication_topology, seed)
        self.mailbox = Mailbox(
            len(self.possible_agents),
            int(self.cfg["graph"]["max_neighbors"]),
            int(self.cfg["model"]["message_dim"]),
        )
        self.step_index = 0
        self.agents = self.possible_agents.copy()
        observations = self._observations()
        infos = {
            agent: {
                "coordinate_provenance": f"seeded_virtual:{seed}",
                "physical_degree": int(np.sum(self.physical_topology.neighbors[index] >= 0)),
                "communication_degree": int(np.sum(self.communication_topology.neighbors[index] >= 0)),
            }
            for index, agent in enumerate(self.agents)
        }
        return observations, infos

    def _observations(self) -> dict[str, dict[str, np.ndarray]]:
        assert self.batch is not None and self.mailbox is not None
        snapshot = self.mailbox.snapshot()
        if self.step_index >= self.batch.x.shape[0]:
            return {}
        return {
            agent: {
                "sensor": self.batch.x[self.step_index, index].copy(),
                "sensor_mask": self.batch.mask[self.step_index, index].copy(),
                "mailbox_message": snapshot.payload[index].copy(),
                "mailbox_valid": snapshot.valid[index].copy(),
                "mailbox_age": snapshot.age[index].copy(),
            }
            for index, agent in enumerate(self.agents)
        }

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
        outgoing = np.zeros((node_count, message_dim), dtype=np.float32)
        predictions = np.zeros(node_count, dtype=np.float32)
        costs: dict[str, float] = {}
        for index, agent in enumerate(self.possible_agents):
            action = actions.get(agent, {})
            message = np.asarray(action.get("message", outgoing[index]), dtype=np.float32)
            if message.shape != (message_dim,):
                raise ValueError(f"{agent} message must have shape {(message_dim,)}")
            outgoing[index] = message
            task = np.asarray(action.get("task", 0.0), dtype=np.float32).reshape(-1)
            predictions[index] = float(task[0]) if task.size else 0.0
            costs[agent] = float(self.hardware_cost_model(action))

        self.mailbox.tick()
        self.network.send(outgoing, self.step_index)
        for message in self.network.deliver(self.step_index):
            self._mailbox_delivery(message.receiver, message.sender, message.payload)

        target = self.batch.event_region[self.step_index]
        rewards = {
            agent: -float(abs(predictions[index] - target[index])) - costs[agent]
            for index, agent in enumerate(self.possible_agents)
        }
        infos = {
            agent: {"hardware_cost": costs[agent], "target": float(target[index])}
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
        self.network.disconnect(node)

    def recover(self, node: int) -> None:
        if self.network is None:
            raise RuntimeError("reset() must be called before recovery")
        self.network.recover(node)


__all__ = ["AutoRoleParallelEnv", "HardwareCostModel", "zero_hardware_cost"]
