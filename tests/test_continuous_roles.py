from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autorole.data.types import NormalizationStats
from autorole.hardware.capacity_estimates import deployment_config_sha256
from autorole.models.cell import AutoRoleCell
from autorole.models.role_decoder import ContinuousRoleDecoder, LegacyDiscreteRoleDecoder
from autorole.sim.simulator import AutoRoleSimulator
from autorole.train.staged_training import stage_config_for_data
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


def test_unified_role_head_init_exactly_matches_frozen_numpy_recipe():
    cfg = load_config("configs/continuous_role_unified.yaml")
    cell = AutoRoleCell(cfg)

    scale = 2.0
    rng = np.random.default_rng(cfg["seed"])
    expected_weight = rng.uniform(
        -scale, scale, (cell.role_head.out_features, cell.role_head.in_features)
    ).astype(np.float32)
    expected_bias = rng.uniform(
        -scale, scale, (cell.role_head.out_features,)
    ).astype(np.float32)

    torch.testing.assert_close(
        cell.role_head.weight, torch.from_numpy(expected_weight), rtol=0, atol=0
    )
    torch.testing.assert_close(
        cell.role_head.bias, torch.from_numpy(expected_bias), rtol=0, atol=0
    )
    assert cell.role_head_initialization == {
        "enabled": True,
        "distribution": "uniform",
        "scale": 2.0,
        "seed": cfg["seed"],
    }
    assert not cell.conditional_head_execution.enabled


def test_boolean_role_head_init_uses_uniform_scale_two_and_run_seed():
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["roles"]["heterogeneous_role_head_init"] = True

    cell = AutoRoleCell(cfg)

    assert cell.role_head_initialization == {
        "enabled": True,
        "distribution": "uniform",
        "scale": 2.0,
        "seed": cfg["seed"],
    }


def test_disabled_role_head_init_preserves_pytorch_default():
    absent = load_config("configs/default.yaml")
    configured = deepcopy(absent)
    configured["roles"]["heterogeneous_role_head_init"] = {
        "enabled": False,
        "distribution": "uniform",
        "scale": 2.0,
    }

    torch.manual_seed(19)
    configured_cell = AutoRoleCell(configured)
    torch.manual_seed(19)
    absent_cell = AutoRoleCell(absent)

    assert configured_cell.role_head_initialization == {"enabled": False}
    for name, value in configured_cell.state_dict().items():
        torch.testing.assert_close(value, absent_cell.state_dict()[name], rtol=0, atol=0)


def test_heterogeneous_init_changes_only_role_head_initial_values():
    baseline_cfg = load_config("configs/qat_q7_smoke.yaml")
    heterogeneous_cfg = load_config("configs/continuous_role_unified.yaml")

    torch.manual_seed(29)
    baseline = AutoRoleCell(baseline_cfg)
    torch.manual_seed(29)
    heterogeneous = AutoRoleCell(heterogeneous_cfg)

    for name, value in baseline.state_dict().items():
        if name.startswith("role_head."):
            assert not torch.equal(value, heterogeneous.state_dict()[name])
        else:
            torch.testing.assert_close(
                value, heterogeneous.state_dict()[name], rtol=0, atol=0
            )


@pytest.mark.parametrize(
    "value, message",
    [
        ({"enabled": "yes"}, "enabled must be boolean"),
        ({"distribution": "normal"}, "distribution must be uniform"),
        ({"scale": 0}, "scale must be finite and positive"),
        ({"scale": float("inf")}, "scale must be finite and positive"),
        ({"scale": "wide"}, "scale must be finite and positive"),
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"extra": 1}, "unknown heterogeneous role-head init fields"),
    ],
)
def test_heterogeneous_role_head_init_rejects_invalid_contract(value, message):
    cfg = load_config("configs/continuous_role_smoke.yaml")
    cfg["roles"]["heterogeneous_role_head_init"] = value

    with pytest.raises(ValueError, match=message):
        AutoRoleCell(cfg)


def test_heterogeneous_role_head_init_rejects_legacy_role_mode():
    cfg = load_config("configs/default.yaml")
    cfg["roles"]["heterogeneous_role_head_init"] = True

    with pytest.raises(ValueError, match="requires continuous role mode"):
        AutoRoleCell(cfg)


def test_role_head_initializer_is_training_only_deployment_provenance():
    baseline = load_config("configs/qat_q7_smoke.yaml")
    heterogeneous = load_config("configs/continuous_role_unified.yaml")

    assert baseline["roles"]["mode"] == heterogeneous["roles"]["mode"]
    assert deployment_config_sha256(baseline) == deployment_config_sha256(
        heterogeneous
    )


def test_checkpoint_load_replaces_configured_role_head_initialization():
    source = AutoRoleCell(load_config("configs/qat_q7_smoke.yaml"))
    with torch.no_grad():
        source.role_head.weight.fill_(0.25)
        source.role_head.bias.fill_(-0.5)
    target = AutoRoleCell(load_config("configs/continuous_role_unified.yaml"))

    target.load_state_dict(source.state_dict(), strict=True)

    torch.testing.assert_close(
        target.role_head.weight, source.role_head.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        target.role_head.bias, source.role_head.bias, rtol=0, atol=0
    )


def test_staged_actor_configs_preserve_unified_init_and_dense_heads():
    cfg = load_config("configs/continuous_role_unified.yaml")
    sensor_dim = cfg["model"]["sensor_dim"]
    data = SimpleNamespace(
        node_ids=["a", "b"],
        x=np.zeros((4, 2, sensor_dim), dtype=np.float32),
        normalization=NormalizationStats(
            mean=np.zeros(sensor_dim, dtype=np.float32),
            std=np.ones(sensor_dim, dtype=np.float32),
            channel_names=[f"sensor_{index}" for index in range(sensor_dim)],
            contract={"method": "fixture", "fit_split": "train_only"},
        ),
    )

    for stage in ("student", "autorole", "qat"):
        resolved = stage_config_for_data(
            cfg, data, "labelled_event_detection", stage
        )
        assert resolved["roles"]["heterogeneous_role_head_init"] == {
            "enabled": True,
            "distribution": "uniform",
            "scale": 2.0,
        }
        assert resolved["model"]["conditional_head_execution"] == {
            "mode": "disabled"
        }
        cell = AutoRoleCell(resolved)
        assert cell.role_head_initialization["enabled"] is True
        assert not cell.conditional_head_execution.enabled


def test_explicit_role_head_seed_overrides_run_seed():
    left = load_config("configs/continuous_role_unified.yaml")
    right = deepcopy(left)
    left["seed"] = 1
    right["seed"] = 999
    for cfg in (left, right):
        cfg["roles"]["heterogeneous_role_head_init"]["seed"] = 17

    left_cell = AutoRoleCell(left)
    right_cell = AutoRoleCell(right)

    torch.testing.assert_close(
        left_cell.role_head.weight, right_cell.role_head.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(
        left_cell.role_head.bias, right_cell.role_head.bias, rtol=0, atol=0
    )
    assert left_cell.role_head_initialization["seed"] == 17
