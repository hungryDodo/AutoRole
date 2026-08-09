from __future__ import annotations

from copy import deepcopy
import inspect

import torch

from autorole.models.cell import AutoRoleCell
from autorole.train.reconstruction_policy import ReconstructionRolePolicy
from autorole.utils.config import load_config


def _cfg() -> dict:
    cfg = deepcopy(load_config("configs/continuous_role_smoke.yaml"))
    cfg["data"]["num_nodes"] = 3
    cfg["model"]["sensor_dim"] = 1
    cfg["model"]["task_dim"] = 1
    cfg["model"]["quantization"] = {
        "enabled": True,
        "mode": "qat_q7",
        "int_bits": 8,
        "task_output_scale_log2": 1,
    }
    return cfg


def test_reconstruction_policy_freezes_qat_content_and_keeps_actor_local() -> None:
    cfg = _cfg()
    parent = AutoRoleCell(cfg)
    policy = ReconstructionRolePolicy(
        cfg,
        role_mode="direct",
        concentration=8.0,
        state_dict=parent.state_dict(),
    )
    parameters = dict(policy.named_parameters())

    assert "global_state" not in inspect.signature(policy.step).parameters
    assert all(not value.requires_grad for name, value in parameters.items() if name.startswith("cell."))
    assert all(value.requires_grad for name, value in parameters.items() if name.startswith("gate_head."))
    assert policy.actor_observation_fields == (
        "sensor",
        "sensor_mask",
        "hidden",
        "mailbox_message",
        "mailbox_metadata",
    )

    batch, nodes = 2, 3
    output = policy.step(
        torch.zeros(batch, nodes, 1),
        torch.ones(batch, nodes, 1),
        torch.zeros(batch, nodes, cfg["model"]["hidden_dim"]),
        torch.zeros(batch, nodes, 1, cfg["model"]["message_dim"]),
        torch.zeros(batch, nodes, 1, cfg["model"]["meta_dim"]),
    )

    assert output.task_output.shape == (batch, nodes)
    assert output.gate_mean.shape == (batch, nodes, 5)
    assert output.distribution.mean.shape == (batch, nodes, 5)
    assert torch.isfinite(output.task_output).all()


def test_reconstruction_policy_rejects_float_or_binary_parent() -> None:
    cfg = _cfg()
    state = AutoRoleCell(cfg).state_dict()
    float_cfg = deepcopy(cfg)
    float_cfg["model"]["quantization"] = {"enabled": False, "mode": "float"}
    binary_cfg = deepcopy(cfg)
    binary_cfg["model"]["task_dim"] = 2

    for incompatible in (float_cfg, binary_cfg):
        try:
            ReconstructionRolePolicy(
                incompatible,
                role_mode="direct",
                concentration=8.0,
                state_dict=state,
            )
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("incompatible reconstruction parent was accepted")
