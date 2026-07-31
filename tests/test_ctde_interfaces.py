from __future__ import annotations

import torch

from autorole.models.ctde import build_ctde_modules
from autorole.utils.config import load_config


def test_ctde_actor_is_local_and_teacher_critic_are_training_only_global_modules():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 4
    modules = build_ctde_modules(cfg, global_feature_dim=3)
    batch = 2
    nodes = cfg["data"]["num_nodes"]
    sensor_dim = cfg["model"]["sensor_dim"]
    hidden_dim = cfg["model"]["hidden_dim"]
    message_dim = cfg["model"]["message_dim"]
    neighbor_count = cfg["graph"]["max_neighbors"]
    meta_dim = cfg["model"]["meta_dim"]

    sensor = torch.randn(batch, nodes, sensor_dim)
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(batch, nodes, hidden_dim)
    mailbox = torch.zeros(batch, nodes, neighbor_count, message_dim)
    metadata = torch.zeros(batch, nodes, neighbor_count, meta_dim)
    metadata[..., 0] = 1.0

    next_hidden, role_latent, outgoing, task = modules.actor(
        sensor, mask, hidden, mailbox, metadata
    )
    role_action = modules.actor.decode_role(role_latent)
    value = modules.critic(sensor, mask, torch.zeros(batch, 3))
    teacher_logits = modules.teacher(sensor)

    assert next_hidden.shape == (batch, nodes, hidden_dim)
    assert role_action.gates.shape == (batch, nodes, 5)
    assert outgoing.shape == (batch, nodes, message_dim)
    assert task.shape == (batch, nodes, cfg["model"]["task_dim"])
    assert value.shape == (batch, 1)
    assert teacher_logits.shape == task.shape

    loss = task.square().mean() + value.square().mean() + teacher_logits.square().mean()
    loss.backward()
    assert any(parameter.grad is not None for parameter in modules.actor.parameters())
    assert any(parameter.grad is not None for parameter in modules.critic.parameters())


def test_centralized_critic_is_permutation_invariant_and_variable_size():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 5
    critic = build_ctde_modules(cfg, global_feature_dim=2).critic.eval()
    sensor = torch.randn(3, 5, cfg["model"]["sensor_dim"])
    mask = torch.ones_like(sensor)
    features = torch.randn(3, 2)
    permutation = torch.tensor([3, 0, 4, 1, 2])

    original = critic(sensor, mask, features)
    permuted = critic(sensor[:, permutation], mask[:, permutation], features)
    assert torch.allclose(original, permuted, atol=1e-6)

    smaller = critic(sensor[:, :3], mask[:, :3], features)
    assert smaller.shape == (3, 1)


def test_centralized_information_never_enters_actor_signature():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["data"]["num_nodes"] = 2
    modules = build_ctde_modules(cfg, global_feature_dim=1)
    sensor = torch.randn(1, 2, cfg["model"]["sensor_dim"])
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(1, 2, cfg["model"]["hidden_dim"])
    mailbox = torch.zeros(1, 2, 1, cfg["model"]["message_dim"])
    metadata = torch.zeros(1, 2, 1, cfg["model"]["meta_dim"])

    actor_before = modules.actor(sensor, mask, hidden, mailbox, metadata)[-1]
    value_before = modules.critic(sensor, mask, torch.zeros(1, 1))
    value_after = modules.critic(sensor, mask, torch.ones(1, 1) * 10)
    actor_after = modules.actor(sensor, mask, hidden, mailbox, metadata)[-1]

    assert torch.equal(actor_before, actor_after)
    assert not torch.equal(value_before, value_after)
