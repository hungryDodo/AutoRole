from __future__ import annotations

from types import SimpleNamespace

import torch

from autorole.train.reconstruction_credit_probe import (
    PairedGateProbeConfig,
    run_credit_probe_matrix,
    run_paired_gate_intervention,
)
from test_reconstruction_replay import _cfg, _data


class _MailboxPolicy:
    """Deterministic policy whose task output depends on received messages."""

    def reset(self) -> None:
        return None

    def step(self, sensor, sensor_mask, hidden, mailbox_message, mailbox_metadata):
        del sensor, sensor_mask, mailbox_metadata
        batch, nodes = hidden.shape[:2]
        outgoing = torch.ones(
            batch, nodes, mailbox_message.shape[-1], device=hidden.device
        )
        task = mailbox_message.sum(dim=(-1, -2))
        gates = torch.ones(batch, nodes, 5, device=hidden.device)
        return SimpleNamespace(
            hidden=hidden,
            outgoing=outgoing,
            task_probability=task,
            gate_mean=gates,
        )


def test_paired_message_gate_changes_only_target_coordinate_and_has_externality() -> None:
    cfg = _cfg()
    probe = PairedGateProbeConfig(
        horizon=4,
        episodes=2,
        validation_mask_seed=100_023,
        selection_seed=7,
        mask_ratio=0.75,
        block_length=2,
        resource_coefficient=0.15,
        resource_weights=(0.15, 0.08, 6.48, 0.05, 0.0),
        resource_normalization_reference_uj=6.76,
    )

    result = run_paired_gate_intervention(
        _MailboxPolicy(),
        _data(),
        cfg,
        probe,
        node_index=1,
        gate_name="message",
        device="cpu",
    )

    assert result["gate_name"] == "message"
    assert result["schedule_pairing_valid"] is True
    assert result["exogenous_coordinate_difference_count"] == 1
    assert result["delivery_delta_episode_count"] == 2
    assert result["downstream_task_difference_episode_count"] == 2
    assert result["median_absolute_other_node_task_output_delta"] > 0.0


def test_paired_probe_is_deterministic_and_validation_only() -> None:
    cfg = _cfg()
    probe = PairedGateProbeConfig(
        horizon=3,
        episodes=1,
        validation_mask_seed=100_023,
        selection_seed=7,
        mask_ratio=0.5,
        block_length=2,
        resource_coefficient=0.15,
        resource_weights=(0.15, 0.08, 6.48, 0.05, 0.0),
        resource_normalization_reference_uj=6.76,
    )
    args = (_MailboxPolicy(), _data(), cfg, probe)

    first = run_paired_gate_intervention(
        *args, node_index=1, gate_name="message", device="cpu"
    )
    repeated = run_paired_gate_intervention(
        *args, node_index=1, gate_name="message", device="cpu"
    )

    assert first == repeated
    assert first["split"] == "val"
    assert first["held_out_test_consulted"] is False


def test_credit_probe_matrix_applies_frozen_externality_gate() -> None:
    cfg = _cfg()
    probe = PairedGateProbeConfig(
        horizon=4,
        episodes=1,
        validation_mask_seed=100_023,
        selection_seed=7,
        mask_ratio=0.75,
        block_length=2,
        resource_coefficient=0.15,
        resource_weights=(0.15, 0.08, 6.48, 0.05, 0.0),
        resource_normalization_reference_uj=6.76,
    )

    result = run_credit_probe_matrix(
        _MailboxPolicy(),
        _data(),
        cfg,
        probe,
        device="cpu",
        delivery_delta_min_episodes=1,
        other_node_mae_delta_min=1e-6,
    )

    assert result["coordinate_count"] == 4 * 5
    assert result["held_out_test_consulted"] is False
    assert result["decision"] == "implement_action_conditioned_q_and_counterfactual_baseline"
    assert any(row["gate_name"] == "message" for row in result["passing_coordinates"])
