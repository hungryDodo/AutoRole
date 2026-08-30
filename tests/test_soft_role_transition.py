from __future__ import annotations

import numpy as np
import pytest
import torch

from autorole.graph.topology import named_topology
from autorole.sim.parallel_env import AutoRoleParallelEnv
from autorole.train.soft_role_transition import TensorizedRoleTransition
from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.train.replay_evaluation import environment_actions, observations_to_tensors
from autorole.utils.config import load_config
from test_reconstruction_policy import _cfg


def test_tensorized_role_transition_matches_exact_environment_fields() -> None:
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 3
    cfg["data"]["num_steps"] = 32
    cfg["graph"]["max_neighbors"] = 2
    cfg["hardware"]["max_mailbox_neighbors"] = 4
    topology = named_topology(3, "line", max_neighbors=2)
    env = AutoRoleParallelEnv(
        cfg, physical_topology=topology, communication_topology=topology
    )
    env.reset(seed=31)
    transition = TensorizedRoleTransition(
        topology.neighbors,
        message_dim=int(cfg["model"]["message_dim"]),
        mailbox_slots=4,
        mailbox_ttl=4,
        temperature=0.1,
    )
    rng = np.random.default_rng(31)

    for step in range(32):
        gates = rng.uniform(0.0, 1.0, size=(3, 5)).astype(np.float32)
        if step < 4:
            gates.fill((0.0, 1.0, 0.5, 0.25)[step])
        messages = rng.normal(size=(3, cfg["model"]["message_dim"])).astype(np.float32)
        tasks = rng.normal(size=3).astype(np.float32)
        actions = {
            agent: {
                "role_action": gates[index],
                "message": messages[index],
                "task": [tasks[index]],
            }
            for index, agent in enumerate(env.possible_agents)
        }

        _, _, _, _, infos = env.step(actions)
        actual = transition.step(
            torch.from_numpy(gates),
            torch.from_numpy(messages),
            torch.from_numpy(tasks),
        )

        for index, agent in enumerate(env.possible_agents):
            info = infos[agent]
            assert np.array_equal(actual.active[index].detach().numpy().astype(bool), info["role_active"])
            assert int(actual.payload_elements[index]) == info["payload_elements"]
            assert int(actual.attempted_hops[index]) == info["attempted_hops"]
            assert int(actual.received_messages[index]) == info["received_messages"]
            assert int(actual.received_payload_elements[index]) == info["received_payload_elements"]
            assert float(actual.predictions[index]) == info["task_output"]
        np.testing.assert_array_equal(
            actual.sensor_active.detach().numpy().astype(bool), env._sensor_active
        )
        np.testing.assert_allclose(
            actual.cached_messages.detach().numpy(), env._cached_messages, rtol=0, atol=0
        )
        np.testing.assert_allclose(
            actual.cached_predictions.detach().numpy(), env._cached_predictions, rtol=0, atol=0
        )
        np.testing.assert_allclose(
            actual.mailbox_payload.detach().numpy(), env.mailbox.state.payload, rtol=0, atol=0
        )
        np.testing.assert_array_equal(
            actual.mailbox_valid.detach().numpy(), env.mailbox.state.valid
        )
        np.testing.assert_array_equal(actual.mailbox_age.detach().numpy(), env.mailbox.state.age)
        np.testing.assert_array_equal(
            actual.mailbox_sender.detach().numpy(), env.mailbox.state.sender
        )


def test_tensorized_role_transition_backpropagates_to_all_gate_families() -> None:
    topology = named_topology(3, "line", max_neighbors=2)
    transition = TensorizedRoleTransition(
        topology.neighbors, message_dim=4, mailbox_slots=2, temperature=0.1
    )
    gates = torch.full((8, 3, 5), 0.45, requires_grad=True)
    messages = torch.ones(8, 3, 4)
    tasks = torch.ones(8, 3)
    objective = torch.zeros(())
    for step in range(8):
        output = transition.step(gates[step], messages[step], tasks[step])
        objective = objective + output.predictions.sum() + output.mailbox_payload.sum()
        objective = objective + output.sensor_active.sum() + output.received_payload_elements.sum()

    objective.backward()

    assert gates.grad is not None
    assert torch.isfinite(gates.grad).all()
    assert torch.count_nonzero(gates.grad.sum(dim=(0, 1))).item() == 5


def test_tensorized_transition_preserves_full_local_policy_forward() -> None:
    cfg = _cfg()
    cfg["data"]["num_nodes"] = 3
    cfg["data"]["num_steps"] = 8
    cfg["data"]["channels"] = ["sensor"]
    cfg["graph"]["max_neighbors"] = 4
    cfg["hardware"]["max_mailbox_neighbors"] = 6
    topology = named_topology(3, "line", max_neighbors=4)
    parent = AutoRoleCell(cfg)
    exact_policy = ReconstructionRolePolicy(
        cfg, role_mode="direct", concentration=8.0, state_dict=parent.state_dict()
    )
    soft_policy = ReconstructionRolePolicy(
        cfg, role_mode="direct", concentration=8.0, state_dict=parent.state_dict()
    )
    env = AutoRoleParallelEnv(
        cfg, physical_topology=topology, communication_topology=topology
    )
    observations, _ = env.reset(seed=41)
    transition = TensorizedRoleTransition(
        topology.neighbors,
        message_dim=int(cfg["model"]["message_dim"]),
        mailbox_slots=6,
    )
    exact_hidden = torch.zeros(1, 3, int(cfg["model"]["hidden_dim"]))
    soft_hidden = exact_hidden.clone()

    for step in range(8):
        exact_batch = observations_to_tensors(
            [observations], env.possible_agents, cfg, torch.device("cpu")
        )
        sensor, mask, message, metadata = transition.observations(
            torch.from_numpy(env.batch.x[step]),
            torch.from_numpy(env.batch.mask[step]),
            meta_dim=int(cfg["model"]["meta_dim"]),
        )
        torch.testing.assert_close(sensor.unsqueeze(0), exact_batch.sensor, rtol=0, atol=0)
        torch.testing.assert_close(mask.unsqueeze(0), exact_batch.sensor_mask, rtol=0, atol=0)
        torch.testing.assert_close(message.unsqueeze(0), exact_batch.mailbox_message, rtol=0, atol=0)
        torch.testing.assert_close(metadata.unsqueeze(0), exact_batch.mailbox_metadata, rtol=0, atol=0)
        exact_output = exact_policy.step(
            exact_batch.sensor,
            exact_batch.sensor_mask,
            exact_hidden,
            exact_batch.mailbox_message,
            exact_batch.mailbox_metadata,
        )
        soft_output = soft_policy.step(
            sensor.unsqueeze(0),
            mask.unsqueeze(0),
            soft_hidden,
            message.unsqueeze(0),
            metadata.unsqueeze(0),
        )
        exact_hidden, soft_hidden = exact_output.hidden, soft_output.hidden
        for left, right in (
            (soft_output.hidden, exact_output.hidden),
            (soft_output.outgoing, exact_output.outgoing),
            (soft_output.task_output, exact_output.task_output),
            (soft_output.gate_mean, exact_output.gate_mean),
        ):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        observations, _, _, _, _ = env.step(
            environment_actions(exact_output, env.possible_agents, exact_output.gate_mean)
        )
        transition.step(
            soft_output.gate_mean[0], soft_output.outgoing[0], soft_output.task_output[0]
        )


def test_forced_hard_actions_preserve_declared_schedule_and_payload_gate() -> None:
    topology = named_topology(3, "line", max_neighbors=2)
    transition = TensorizedRoleTransition(
        topology.neighbors, message_dim=4, mailbox_slots=2
    )
    gates = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.6, 0.7, 0.8, 0.9, 1.0],
            [0.5, 0.4, 0.3, 0.2, 0.1],
        ],
        dtype=torch.float32,
    )
    forced = torch.tensor(
        [[1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 1, 1, 1, 1]],
        dtype=torch.float32,
    )
    output = transition.step(
        gates, torch.ones(3, 4), torch.ones(3), forced_active=forced
    )
    assert torch.equal(output.active, forced)
    assert torch.equal(output.payload_elements, torch.tensor([2, 4, 1]))


def test_forced_and_scheduled_modes_cannot_mix_without_reset() -> None:
    transition = TensorizedRoleTransition(
        named_topology(2, "line", max_neighbors=1).neighbors,
        message_dim=2,
        mailbox_slots=1,
    )
    gates = torch.full((2, 5), 0.5)
    transition.step(gates, torch.ones(2, 2), torch.ones(2), forced_active=torch.ones_like(gates))
    with pytest.raises(ValueError, match="cannot mix"):
        transition.step(gates, torch.ones(2, 2), torch.ones(2))
    transition.reset()
    transition.step(gates, torch.ones(2, 2), torch.ones(2))
