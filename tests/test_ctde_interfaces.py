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
