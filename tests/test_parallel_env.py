from __future__ import annotations

import numpy as np

from autorole.graph.topology import named_topology
from autorole.sim.network_backend import InMemoryNetworkBackend, NetworkFaultModel
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.utils.config import load_config


def test_network_backend_delay_disconnect_drop_and_recovery():
    topology = named_topology(3, "line", max_neighbors=2)
    trace = []
    faults = NetworkFaultModel(delay_steps=1)
    backend = InMemoryNetworkBackend(topology, faults, seed=7, trace_sink=trace.append)
    outgoing = np.arange(12, dtype=np.float32).reshape(3, 4)

    backend.disconnect(1)
    backend.send(outgoing, sequence=0)
    assert backend.deliver(0) == []
    assert backend.deliver(1) == []

    backend.recover(1)
    backend.send(outgoing, sequence=2)
    assert backend.deliver(2) == []
    delivered = backend.deliver(3)
    assert delivered
    assert {(message.sender, message.receiver) for message in delivered} == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert {event["event"] for event in trace} >= {"disconnect", "recover", "enqueue", "deliver"}

    backend.fault_model.drop_probability = 1.0
    backend.send(outgoing, sequence=4)
    assert backend.deliver(5) == []


def test_parallel_env_has_local_observations_and_parallel_step_semantics():
    cfg = load_config("configs/default.yaml")
    cfg["data"]["num_nodes"] = 5
    cfg["data"]["num_steps"] = 3
    cfg["graph"]["max_neighbors"] = 4
    physical = named_topology(5, "mesh", max_neighbors=4)
    communication = named_topology(5, "ring", max_neighbors=4)
    traces = []

    def network_factory(topology, seed):
        return InMemoryNetworkBackend(
            topology,
            NetworkFaultModel(delay_steps=1),
            seed=seed,
            trace_sink=traces.append,
        )

    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=physical,
        communication_topology=communication,
        network_factory=network_factory,
        hardware_cost_model=lambda action: float(np.mean(action.get("role_action", [0]))) * 0.01,
    )
    observations, infos = env.reset(seed=19)
    assert set(observations) == set(env.possible_agents)
    assert "positions" not in observations["node_0"]
    assert "global_state" not in observations["node_0"]
    assert infos["node_0"]["coordinate_provenance"] == "seeded_virtual:19"
    assert infos["node_0"]["physical_degree"] == 4
    assert infos["node_0"]["communication_degree"] == 2

    action = {
        agent: {
            "message": np.full(cfg["model"]["message_dim"], index, dtype=np.float32),
            "task": np.array([0.25], dtype=np.float32),
            "role_action": np.full(5, 0.5, dtype=np.float32),
        }
        for index, agent in enumerate(env.possible_agents)
    }
    env.disconnect(2)
    observations, rewards, terminations, truncations, step_infos = env.step(action)
    assert set(rewards) == set(env.possible_agents)
    assert not any(terminations.values())
    assert not any(truncations.values())
    assert step_infos["node_0"]["hardware_cost"] == 0.005
    env.recover(2)
    env.step(action)
    observations, _, _, truncations, _ = env.step(action)
    assert observations == {}
    assert all(truncations.values())
    assert env.agents == []
    assert any(event["event"] == "recover" for event in traces)
