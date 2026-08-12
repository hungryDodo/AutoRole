"""Dataset-specific wrapper and losses for the N0 UCI proxy quality screen."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math

import torch
from torch import nn

from autorole.models.n0_candidates import N0CoreState, N0SharedCore, build_n0_candidate


@dataclass(frozen=True)
class ProxyRollout:
    reconstruction: torch.Tensor
    forecast: torch.Tensor
    sensor_mask: torch.Tensor


class N0UciProxyModel(nn.Module):
    """One exact shared core plus separately counted UCI adapter/task heads."""

    def __init__(self, candidate_id: str) -> None:
        super().__init__()
        self.core: N0SharedCore = build_n0_candidate(candidate_id)
        hidden = self.core.hidden_dim
        self.raw_adapter = nn.Linear(1, hidden)
        self.reconstruction_head = nn.Linear(hidden, 1)
        self.forecast_head = nn.Linear(hidden, 1)

    @property
    def dataset_specific_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for module in (self.raw_adapter, self.reconstruction_head, self.forecast_head)
            for parameter in module.parameters()
        )

    @staticmethod
    def _sender_ids(batch: int, nodes: int, slots: int, device: torch.device) -> torch.Tensor:
        if slots != nodes:
            raise ValueError("UCI proxy canonical sender slots must equal the fixed node roster")
        identifiers = torch.arange(slots, dtype=torch.int64, device=device)
        identifiers = identifiers.view(1, 1, slots).expand(batch, nodes, slots).clone()
        return identifiers

    @staticmethod
    def _prior_mailbox(
        messages: torch.Tensor,
        available: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build directed path-neighbor slots in canonical ascending sender order."""

        batch, nodes, message_dim = messages.shape
        mailbox = messages.new_zeros((batch, nodes, nodes, message_dim))
        mask = torch.zeros((batch, nodes, nodes), dtype=torch.bool, device=messages.device)
        sender_ids = N0UciProxyModel._sender_ids(batch, nodes, nodes, messages.device)
        if available:
            for recipient in range(nodes):
                for sender in (recipient - 1, recipient + 1):
                    if 0 <= sender < nodes:
                        mailbox[:, recipient, sender] = messages[:, sender]
                        mask[:, recipient, sender] = True
        sender_ids = torch.where(mask, sender_ids, torch.full_like(sender_ids, -1))
        return mailbox, mask, sender_ids

    def rollout(
        self,
        values: torch.Tensor,
        observed: torch.Tensor,
        reconstruction_visible: torch.Tensor,
        *,
        zero_mailbox: bool = False,
    ) -> ProxyRollout:
        if (
            values.dtype != torch.float32
            or values.ndim != 4
            or values.shape[2:] != (6, 1)
            or observed.dtype is not torch.bool
            or observed.shape != values.shape
            or reconstruction_visible.dtype is not torch.bool
            or reconstruction_visible.shape != values.shape
            or not torch.isfinite(values[observed]).all()
        ):
            raise ValueError("UCI proxy batch must be finite float32 [batch,time,6,1]")
        batch, steps, nodes, _ = values.shape
        state: N0CoreState = self.core.reset_state(batch, nodes, device=values.device)
        prior_messages = values.new_zeros((batch, nodes, self.core.message_dim))
        reconstruction_rows, forecast_rows = [], []
        for step in range(steps):
            visible = observed[:, step] & reconstruction_visible[:, step]
            raw = torch.where(visible, values[:, step], torch.zeros_like(values[:, step]))
            sensor = torch.tanh(self.raw_adapter(raw))
            sensor_mask = visible.expand_as(sensor)
            mailbox, mailbox_mask, sender_ids = self._prior_mailbox(
                prior_messages, available=step > 0
            )
            if zero_mailbox:
                mailbox = torch.zeros_like(mailbox)
                mailbox_mask = torch.zeros_like(mailbox_mask)
                sender_ids = torch.full_like(sender_ids, -1)
            output, state = self.core(
                sensor, sensor_mask, state, mailbox, mailbox_mask, sender_ids
            )
            reconstruction_rows.append(self.reconstruction_head(state.hidden))
            forecast_rows.append(self.forecast_head(state.hidden))
            prior_messages = output.message
        return ProxyRollout(
            reconstruction=torch.stack(reconstruction_rows, dim=1),
            forecast=torch.stack(forecast_rows, dim=1),
            sensor_mask=observed,
        )


def deterministic_reconstruction_mask(
    cycle_ids: tuple[str, ...], *, steps: int, nodes: int, ratio: float, seed: int
) -> torch.Tensor:
    if not cycle_ids or steps <= 1 or nodes <= 0 or not math.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError("proxy reconstruction-mask settings are invalid")
    result = torch.zeros((len(cycle_ids), steps, nodes, 1), dtype=torch.bool)
    for row, cycle_id in enumerate(cycle_ids):
        digest = sha256(f"n0-uci-proxy-mask-v1:{seed}:{cycle_id}".encode()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
        order = torch.randperm(steps * nodes, generator=generator)
        count = max(1, round(steps * nodes * ratio))
        result[row].view(-1)[order[:count]] = True
    return result


def proxy_losses(
    rollout: ProxyRollout,
    target: torch.Tensor,
    reconstruction_hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if target.shape != rollout.reconstruction.shape or reconstruction_hidden.shape != target.shape:
        raise ValueError("proxy loss tensors have different shapes")
    reconstruction_mask = rollout.sensor_mask & reconstruction_hidden
    forecast_mask = rollout.sensor_mask[:, 1:] & rollout.sensor_mask[:, :-1]
    if not reconstruction_mask.any() or not forecast_mask.any():
        raise ValueError("proxy loss lacks observed reconstruction or forecast targets")
    reconstruction = torch.mean(
        torch.square(rollout.reconstruction[reconstruction_mask] - target[reconstruction_mask])
    )
    forecast = torch.mean(
        torch.square(rollout.forecast[:, :-1][forecast_mask] - target[:, 1:][forecast_mask])
    )
    if not torch.isfinite(reconstruction) or not torch.isfinite(forecast):
        raise RuntimeError("proxy loss is non-finite")
    return reconstruction, forecast


def proxy_cycle_metrics(
    rollout: ProxyRollout,
    target: torch.Tensor,
    reconstruction_hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one reconstruction and forecast RMSE per complete acquisition cycle."""

    if target.shape != rollout.reconstruction.shape or reconstruction_hidden.shape != target.shape:
        raise ValueError("proxy metric tensors have different shapes")
    reconstruction_mask = rollout.sensor_mask & reconstruction_hidden
    forecast_mask = rollout.sensor_mask[:, 1:] & rollout.sensor_mask[:, :-1]
    reconstruction_error = torch.square(rollout.reconstruction - target)
    forecast_error = torch.square(rollout.forecast[:, :-1] - target[:, 1:])
    reconstruction_count = reconstruction_mask.flatten(1).sum(dim=1)
    forecast_count = forecast_mask.flatten(1).sum(dim=1)
    if torch.any(reconstruction_count <= 0) or torch.any(forecast_count <= 0):
        raise ValueError("every proxy cycle needs reconstruction and forecast targets")
    reconstruction_rmse = torch.sqrt(
        (reconstruction_error * reconstruction_mask).flatten(1).sum(dim=1)
        / reconstruction_count
    )
    forecast_rmse = torch.sqrt(
        (forecast_error * forecast_mask).flatten(1).sum(dim=1) / forecast_count
    )
    if not torch.isfinite(reconstruction_rmse).all() or not torch.isfinite(forecast_rmse).all():
        raise RuntimeError("proxy cycle metric is non-finite")
    return reconstruction_rmse, forecast_rmse


__all__ = [
    "N0UciProxyModel", "ProxyRollout", "deterministic_reconstruction_mask",
    "proxy_cycle_metrics", "proxy_losses",
]
