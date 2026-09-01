from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import subprocess
import sys

from autorole.graph.topology import named_topology
from autorole.sim.network_backend import InMemoryNetworkBackend, NetworkFaultModel
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.sim.role_schedule import DutyCycleScheduler
from autorole.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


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


def test_parallel_env_uses_deployment_mailbox_capacity_not_graph_degree() -> None:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 3
    cfg["data"]["num_steps"] = 1
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 4
    topology = named_topology(3, "line", max_neighbors=2)
    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=topology,
        communication_topology=topology,
    )

    observations, _ = env.reset(seed=23)

    assert env.mailbox is not None
    assert env.mailbox.max_neighbors == 4
    assert observations["node_0"]["mailbox_message"].shape == (
        4,
        cfg["model"]["message_dim"],
    )
    assert observations["node_0"]["mailbox_valid"].shape == (4,)


def test_continuous_role_gates_change_real_environment_behavior():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 3
    cfg["data"]["num_steps"] = 2
    cfg["graph"]["max_neighbors"] = 2
    topology = named_topology(3, "ring", max_neighbors=2)
    traces = []

    def network_factory(graph, seed):
        return InMemoryNetworkBackend(graph, seed=seed, trace_sink=traces.append)

    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=topology,
        communication_topology=topology,
        network_factory=network_factory,
    )
    env.reset(seed=5)
    actions = {
        "node_0": {
            "message": np.ones(cfg["model"]["message_dim"], dtype=np.float32),
            "task": [1.0],
            "role_action": [0.0, 1.0, 1.0, 0.0, 1.0],
        },
        "node_1": {
            "message": np.ones(cfg["model"]["message_dim"], dtype=np.float32),
            "task": [1.0],
            "role_action": [1.0, 0.0, 1.0, 1.0, 1.0],
        },
        "node_2": {
            "message": np.arange(cfg["model"]["message_dim"], dtype=np.float32),
            "task": [1.0],
            "role_action": [1.0, 1.0, 1.0, 0.5, 1.0],
        },
    }

    observations, _, _, _, infos = env.step(actions)

    assert np.count_nonzero(observations["node_0"]["sensor_mask"]) == 0
    assert not any(event.get("src") == 0 and event["event"] == "enqueue" for event in traces)
    assert not any(event.get("dst") == 1 and event["event"] == "enqueue" for event in traces)
    assert infos["node_2"]["payload_elements"] == cfg["model"]["message_dim"] // 2
    assert not infos["node_2"]["role_active"][3]
    assert infos["node_0"]["attempted_hops"] == 0
    assert infos["node_1"]["attempted_hops"] == 2
    assert infos["node_1"]["attempted_hop_payload_elements"] == 2 * cfg["model"]["message_dim"]
    assert infos["node_0"]["received_messages"] == 1
    assert infos["node_1"]["received_messages"] == 0
    assert infos["node_0"]["role_switch_l1"] == 0.0
    assert "task_output" in infos["node_2"]


def test_task_gate_off_is_penalized_as_abstention_not_negative_prediction():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 2
    cfg["data"]["num_steps"] = 1
    cfg["graph"]["max_neighbors"] = 1
    cfg.setdefault("environment", {})["task_abstain_penalty"] = 0.75
    topology = named_topology(2, "line", max_neighbors=1)
    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=topology,
        communication_topology=topology,
    )
    env.reset(seed=11)
    actions = {
        agent: {
            "message": np.zeros(cfg["model"]["message_dim"], dtype=np.float32),
            "task": [0.0],
            "role_action": [1.0, 1.0, 1.0, 1.0, 0.0],
        }
        for agent in env.possible_agents
    }

    _, rewards, _, _, infos = env.step(actions)

    assert all(reward == -0.75 for reward in rewards.values())
    assert all(not info["task_active"] for info in infos.values())
    assert all(info["task_error"] == 0.75 for info in infos.values())


def test_parallel_env_emits_role_update_and_one_shot_recovery_cost_events():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 2
    cfg["data"]["num_steps"] = 2
    cfg["graph"]["max_neighbors"] = 1
    topology = named_topology(2, "line", max_neighbors=1)
    observed = []

    def record_cost(action):
        observed.append(action.copy())
        return 0.0

    env = AutoRoleParallelEnv(
        cfg,
        physical_topology=topology,
        communication_topology=topology,
        hardware_cost_model=record_cost,
    )
    env.reset(seed=13)
    env.disconnect(1)
    env.recover(1)
    actions = {
        agent: {
            "message": np.ones(cfg["model"]["message_dim"], dtype=np.float32),
            "task": [0.0],
            "role_action": [1.0] * 5,
            "role_update_event": index == 1,
        }
        for index, agent in enumerate(env.possible_agents)
    }

    _, _, _, _, first = env.step(actions)
    _, _, _, _, second = env.step(actions)

    assert first["node_1"]["role_update_event"] == 1
    assert first["node_1"]["fault_recovery_event"] == 1
    assert first["node_0"]["fault_recovery_event"] == 0
    assert second["node_1"]["fault_recovery_event"] == 0
    assert observed[1]["fault_recovery_event"] == 1
    assert observed[3]["fault_recovery_event"] == 0


def test_duty_cycle_scheduler_is_seed_free_and_fractional():
    scheduler = DutyCycleScheduler(1)
    gates = np.full((1, 5), 0.5, dtype=np.float32)

    first = scheduler.step(gates)
    second = scheduler.step(gates)

    assert not first.active.any()
    assert second.active.all()


def test_sim_backend_benchmark_has_dry_run():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/sim/benchmark_sim_backend.py"),
            "--nodes",
            "5",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["nodes"] == [5]
