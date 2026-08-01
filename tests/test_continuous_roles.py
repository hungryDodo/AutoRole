from __future__ import annotations

import torch

from autorole.models.cell import AutoRoleCell
from autorole.models.role_decoder import ContinuousRoleDecoder, LegacyDiscreteRoleDecoder
from autorole.sim.simulator import AutoRoleSimulator
from autorole.utils.config import load_config


def test_continuous_decoder_maps_independent_latent_dimensions():
    decoder = ContinuousRoleDecoder(latent_dim=5)
    latent = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])
    action = decoder(latent)

    assert action.gates.shape == (1, 5)
    torch.testing.assert_close(
        action.gates,
        torch.tensor([[0, 64, 128, 192, 255]], dtype=torch.float32) / 255.0,
    )


def test_legacy_decoder_forward_is_hard_exported_q8_with_soft_gradient():
    decoder = LegacyDiscreteRoleDecoder(load_config("configs/default.yaml"))
    logits = torch.zeros(1, 5, requires_grad=True)
    action = decoder(logits)

    assert decoder.action_table_q8.tolist() == [
        [15, 0, 15, 0, 0],
        [63, 63, 63, 26, 26],
        [255, 127, 255, 205, 205],
        [63, 223, 127, 154, 154],
        [127, 127, 127, 102, 102],
    ]
    torch.testing.assert_close(action.gates, decoder.action_table[0:1])
    action.gates.sum().backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad) > 0


def test_legacy_checkpoint_cannot_override_config_owned_action_table():
    decoder = LegacyDiscreteRoleDecoder(load_config("configs/default.yaml"))
    historical = decoder.state_dict()
    historical["action_table"] = torch.full_like(historical["action_table"], 0.5)

    decoder.load_state_dict(historical, strict=True)

    assert decoder.action_table_q8[1].tolist() == [63, 63, 63, 26, 26]


def test_legacy_and_continuous_role_modes_share_actor_interface():
    legacy_cfg = load_config("configs/default.yaml")
    continuous_cfg = load_config("configs/continuous_role_smoke.yaml")
    legacy = AutoRoleCell(legacy_cfg)
    continuous = AutoRoleCell(continuous_cfg)

    assert isinstance(legacy.role_decoder, LegacyDiscreteRoleDecoder)
    assert isinstance(continuous.role_decoder, ContinuousRoleDecoder)

    batch, nodes = 1, 3
    sensor = torch.zeros(batch, nodes, continuous.sensor_dim)
    mask = torch.ones_like(sensor)
    hidden = torch.zeros(batch, nodes, continuous.hidden_dim)
    messages = torch.zeros(batch, nodes, 4, continuous.message_dim)
    metadata = torch.zeros(batch, nodes, 4, continuous.meta_dim)
    metadata[..., 0] = 1.0

    next_hidden, role_latent, outgoing, task = continuous.forward_step(
        sensor, mask, hidden, messages, metadata
    )
    action = continuous.decode_role(role_latent)
    assert next_hidden.shape == (batch, nodes, continuous.hidden_dim)
    assert role_latent.shape == (batch, nodes, 5)
    assert action.gates.shape == (batch, nodes, 5)
    assert outgoing.shape == (batch, nodes, continuous.message_dim)
    assert task.shape == (batch, nodes, continuous.task_dim)


def test_simulator_exposes_latent_and_action_summary():
    simulator = AutoRoleSimulator(load_config("configs/continuous_role_smoke.yaml"))
    sample = next(simulator.steps(1))

    assert sample["role_latent"].shape[-1] == 5
    assert sample["role_actions"].shape == sample["role_latent"].shape
