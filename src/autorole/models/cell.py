from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from autorole.models.conditional_execution import ConditionalHeadExecution
from autorole.models.message_routing import (
    HardDualExpertMessageHead,
    RoleGatedResidualMessageHead,
    build_message_head,
    message_head_mode_from_config,
)
from autorole.models.quant import (
    Q7_SCALE,
    fake_quant_q7,
    fake_trunc_q7,
    q7_linear,
    task_output_scale_log2_from_config,
)
from autorole.models.role_decoder import RoleActionTensor, build_role_decoder


class AutoRoleCell(nn.Module):
    """Shared local cell executed by every node.

    Shapes:
        sensor:        [B, N, sensor_dim]
        sensor_mask:   [B, N, sensor_dim]
        h:             [B, N, hidden_dim]
        mailbox_msg:   [B, N, M, message_dim]
        mailbox_meta:  [B, N, M, meta_dim] = valid, age, link_quality, degree_or_slot
    """

    def __init__(self, cfg: Dict):
        super().__init__()
        m = cfg["model"]
        self.sensor_dim = int(m["sensor_dim"])
        self.hidden_dim = int(m["hidden_dim"])
        self.message_dim = int(m["message_dim"])
        self.task_dim = int(m["task_dim"])
        self.meta_dim = int(m.get("meta_dim", 4))
        self.state_depth = int(m.get("state_depth", 2))
        if self.state_depth < 2 or self.state_depth > 4:
            raise ValueError("model.state_depth must be between 2 and 4 for firmware export")
        se = int(m.get("sensor_embed_dim", 16))
        me = int(m.get("msg_embed_dim", 16))
        role_count = int(m.get("role_count", 5))
        role_latent_dim = int(m.get("role_latent_dim", role_count))
        self.role_mode = cfg.get("roles", {}).get("mode", "legacy_discrete")
        quant_cfg = m.get("quantization", {})
        self.quantization_mode = str(quant_cfg.get("mode", "float"))
        if self.quantization_mode not in {"float", "qat_q7"}:
            raise ValueError(f"unknown model quantization mode: {self.quantization_mode}")
        task_scale_log2 = task_output_scale_log2_from_config(cfg)
        if task_scale_log2 and (
            self.quantization_mode != "qat_q7" or self.role_mode != "continuous"
        ):
            raise ValueError("scaled task output requires continuous-role Q7 inference")
        self.task_output_scale_log2 = int(task_scale_log2)
        self.task_output_scale = float(1 << self.task_output_scale_log2)
        if self.role_mode == "continuous" and role_latent_dim != role_count:
            raise ValueError(
                "continuous role_latent_dim must equal role_count in the legacy export-compatible cell"
            )
        self.conditional_head_execution = ConditionalHeadExecution.from_config(cfg)
        self.message_head_mode = message_head_mode_from_config(cfg)

        self.sensor_encoder = nn.Sequential(
            nn.Linear(self.sensor_dim * 2, se), nn.ReLU(), nn.Linear(se, se), nn.ReLU()
        )
        self.message_encoder = nn.Sequential(
            nn.Linear(self.message_dim + self.meta_dim, me), nn.ReLU(), nn.Linear(me, me), nn.ReLU()
        )
        agg_dim = me * 2 + 2  # mean, max, degree, missing ratio
        state_layers: list[nn.Module] = [
            nn.Linear(self.hidden_dim + se + agg_dim, self.hidden_dim * 2),
            nn.ReLU(),
        ]
        for _ in range(self.state_depth - 2):
            state_layers.extend(
                [nn.Linear(self.hidden_dim * 2, self.hidden_dim * 2), nn.ReLU()]
            )
        state_layers.append(nn.Linear(self.hidden_dim * 2, self.hidden_dim))
        self.state_update = nn.Sequential(*state_layers)
        self.role_head = nn.Linear(self.hidden_dim, role_count)
        self.msg_head = build_message_head(
            cfg, self.hidden_dim, role_count, self.message_dim
        )
        self.task_head = nn.Linear(self.hidden_dim, self.task_dim)
        self.role_decoder = build_role_decoder(cfg)
        self.role_head_initialization = self._initialize_role_head(cfg)
        self.reset_head_execution_counters()
        self.reset_head_execution_schedule()

    @torch.no_grad()
    def _initialize_role_head(self, cfg: Mapping[str, object]) -> dict[str, object]:
        """Apply the opt-in initializer used by the unified CTDE recipe.

        The dedicated NumPy generator deliberately reproduces the frozen
        monkey-patch experiments without mutating NumPy or PyTorch global RNG
        state. Checkpoint loading still replaces these initial values normally.
        """

        roles = cfg.get("roles", {})
        if not isinstance(roles, Mapping):
            raise ValueError("roles config must be a mapping")
        raw = roles.get("heterogeneous_role_head_init")
        if raw is None or raw is False:
            return {"enabled": False}
        if raw is True:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(
                "roles.heterogeneous_role_head_init must be a boolean or mapping"
            )
        unknown = set(raw) - {"enabled", "distribution", "scale", "seed"}
        if unknown:
            raise ValueError(
                "unknown heterogeneous role-head init fields: "
                + ", ".join(sorted(str(name) for name in unknown))
            )
        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("heterogeneous role-head init enabled must be boolean")
        if not enabled:
            return {"enabled": False}
        if self.role_mode != "continuous":
            raise ValueError(
                "heterogeneous role-head initialization requires continuous role mode"
            )
        distribution = str(raw.get("distribution", "uniform"))
        if distribution != "uniform":
            raise ValueError("heterogeneous role-head distribution must be uniform")
        scale_raw = raw.get("scale", 2.0)
        if isinstance(scale_raw, bool):
            raise ValueError("heterogeneous role-head scale must be finite and positive")
        try:
            scale = float(scale_raw)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "heterogeneous role-head scale must be finite and positive"
            ) from error
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("heterogeneous role-head scale must be finite and positive")
        seed_raw = raw.get("seed", cfg.get("seed", 0))
        if seed_raw is None:
            seed_raw = cfg.get("seed", 0)
        if not isinstance(seed_raw, int) or isinstance(seed_raw, bool) or seed_raw < 0:
            raise ValueError("heterogeneous role-head seed must be a non-negative integer")
        seed = int(seed_raw)

        rng = np.random.default_rng(seed)
        weight = rng.uniform(
            -scale, scale, (self.role_head.out_features, self.role_head.in_features)
        ).astype(np.float32)
        bias = rng.uniform(-scale, scale, (self.role_head.out_features,)).astype(
            np.float32
        )
        self.role_head.weight.copy_(
            torch.from_numpy(weight).to(
                device=self.role_head.weight.device, dtype=self.role_head.weight.dtype
            )
        )
        self.role_head.bias.copy_(
            torch.from_numpy(bias).to(
                device=self.role_head.bias.device, dtype=self.role_head.bias.dtype
            )
        )
        return {
            "enabled": True,
            "distribution": distribution,
            "scale": scale,
            "seed": seed,
        }

    @property
    def qat_q7(self) -> bool:
        return self.quantization_mode == "qat_q7"

    @staticmethod
    def _q7_mlp(module: nn.Sequential, x: torch.Tensor, *, final_relu: bool) -> torch.Tensor:
        linear_layers = [layer for layer in module if isinstance(layer, nn.Linear)]
        for index, layer in enumerate(linear_layers):
            x = q7_linear(
                x,
                layer,
                relu=final_relu if index + 1 == len(linear_layers) else True,
            )
        return x

    def _aggregate_q7(self, mailbox_msg: torch.Tensor, mailbox_meta: torch.Tensor) -> torch.Tensor:
        _, _, slot_count, _ = mailbox_msg.shape
        valid = (mailbox_meta[..., :1] > 0).to(mailbox_msg.dtype)
        encoded_input = torch.cat(
            [fake_quant_q7(mailbox_msg), fake_quant_q7(mailbox_meta)], dim=-1
        )
        encoded = self._q7_mlp(self.message_encoder, encoded_input, final_relu=True) * valid
        degree = valid.sum(dim=2)
        mean = fake_trunc_q7(encoded.sum(dim=2) / degree.clamp_min(1.0))
        masked = encoded.masked_fill(valid <= 0, -1.0)
        maximum = masked.max(dim=2).values
        maximum = torch.where(degree > 0, maximum, torch.zeros_like(maximum))
        degree_q7 = torch.floor(degree * 127.0 / max(slot_count, 1)) * Q7_SCALE
        missing_q7 = 127.0 * Q7_SCALE - degree_q7
        return torch.cat([mean, maximum, degree_q7, missing_q7], dim=-1)

    def aggregate(self, mailbox_msg: torch.Tensor, mailbox_meta: torch.Tensor) -> torch.Tensor:
        if self.qat_q7:
            return self._aggregate_q7(mailbox_msg, mailbox_meta)
        b, n, m, _ = mailbox_msg.shape
        valid = mailbox_meta[..., :1].clamp(0, 1)
        z = self.message_encoder(torch.cat([mailbox_msg, mailbox_meta], dim=-1)) * valid
        degree = valid.sum(dim=2).clamp_min(1.0)
        mean = z.sum(dim=2) / degree
        masked = z.masked_fill(valid <= 0, -1e4)
        maxv = masked.max(dim=2).values
        maxv = torch.where(maxv < -1e3, torch.zeros_like(maxv), maxv)
        degree_feat = degree.squeeze(-1) / max(m, 1)
        missing = 1.0 - degree_feat
        return torch.cat([mean, maxv, degree_feat.unsqueeze(-1), missing.unsqueeze(-1)], dim=-1)

    def reset_head_execution_counters(self) -> None:
        self._head_execution_counters = {
            "message_head_calls": 0,
            "task_head_calls": 0,
            "message_head_rows": 0,
            "task_head_rows": 0,
            "message_head_skips": 0,
            "task_head_skips": 0,
        }

    def reset_head_execution_schedule(self) -> None:
        """Reset non-checkpointed duty credit, cached outputs, and validity."""

        self._head_schedule_credit: dict[str, torch.Tensor] = {}
        self._head_output_cache: dict[str, torch.Tensor] = {}
        self._last_head_active: dict[str, torch.Tensor] = {}

    def head_execution_validity(self) -> dict[str, torch.Tensor]:
        """Return fresh-output masks from the most recent forward."""

        return {name: value.clone() for name, value in self._last_head_active.items()}

    def train(self, mode: bool = True):
        if mode != self.training:
            self.reset_head_execution_schedule()
        return super().train(mode)

    def head_execution_counters(self) -> dict[str, int]:
        """Return host-testable evidence of actual head dispatches and skipped rows."""

        return dict(self._head_execution_counters)

    def _scheduled_head_active(
        self, name: str, gate: torch.Tensor
    ) -> torch.Tensor:
        gate_q8 = torch.round(gate.detach() * 255.0).clamp(0, 255).to(torch.int32)
        credit = self._head_schedule_credit.get(name)
        if credit is None or credit.shape != gate_q8.shape or credit.device != gate.device:
            credit = torch.zeros_like(gate_q8, dtype=torch.int32, device=gate.device)
        total = credit + gate_q8
        active = total >= self.conditional_head_execution.credit_denominator_q8
        self._head_schedule_credit[name] = (
            total
            - active.to(torch.int32)
            * self.conditional_head_execution.credit_denominator_q8
        )
        return active

    def _execute_head(
        self,
        name: str,
        layer: nn.Module,
        inputs: torch.Tensor,
        active: torch.Tensor | None,
        *,
        qat_q7: bool,
        tanh: bool,
    ) -> torch.Tensor:
        flattened = inputs.reshape(-1, inputs.shape[-1])
        row_count = flattened.shape[0]
        if active is None:
            selected = flattened
            active_count = row_count
            active_flat = None
        else:
            active_flat = active.reshape(-1).to(dtype=torch.bool)
            active_count = int(active_flat.sum().item())
            selected = flattened[active_flat]
        self._head_execution_counters[f"{name}_skips"] += row_count - active_count
        if active_count == 0:
            cached = self._head_output_cache.get(name)
            if cached is None or cached.shape != (*inputs.shape[:-1], layer.out_features):
                cached = inputs.new_zeros((*inputs.shape[:-1], layer.out_features))
            self._last_head_active[name] = active.reshape(inputs.shape[:-1]).clone()
            self._head_output_cache[name] = cached.detach().clone()
            return cached.clone()

        self._head_execution_counters[f"{name}_calls"] += 1
        self._head_execution_counters[f"{name}_rows"] += active_count
        if qat_q7 and isinstance(
            layer, (HardDualExpertMessageHead, RoleGatedResidualMessageHead)
        ):
            output = layer.q7_forward(selected)
        else:
            output = q7_linear(selected, layer, relu=False) if qat_q7 else layer(selected)
        if tanh and not qat_q7:
            output = torch.tanh(output)
        if active_flat is None:
            full = output.reshape(*inputs.shape[:-1], layer.out_features)
            self._last_head_active[name] = torch.ones(
                inputs.shape[:-1], dtype=torch.bool, device=inputs.device
            )
            self._head_output_cache[name] = full.detach().clone()
            return full
        cached = self._head_output_cache.get(name)
        if cached is None or cached.shape != (*inputs.shape[:-1], layer.out_features):
            cached = inputs.new_zeros((*inputs.shape[:-1], layer.out_features))
        merged = cached.reshape(row_count, layer.out_features).clone()
        merged[active_flat] = output
        full = merged.reshape(*inputs.shape[:-1], layer.out_features)
        self._last_head_active[name] = active.reshape(inputs.shape[:-1]).clone()
        self._head_output_cache[name] = full.detach().clone()
        return full

    def forward_step(
        self, sensor, sensor_mask, h, mailbox_msg, mailbox_meta
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.qat_q7:
            valid_sensor = (sensor_mask > 0).to(sensor.dtype)
            sensor_input = torch.cat(
                [fake_quant_q7(sensor) * valid_sensor, valid_sensor * (127.0 * Q7_SCALE)],
                dim=-1,
            )
            e = self._q7_mlp(self.sensor_encoder, sensor_input, final_relu=True)
            a = self.aggregate(mailbox_msg, mailbox_meta)
            hidden = fake_quant_q7(h)
            delta = self._q7_mlp(
                self.state_update, torch.cat([hidden, e, a], dim=-1), final_relu=False
            )
            h_next = fake_quant_q7((hidden + delta).clamp(-1.0, 127.0 * Q7_SCALE))
            role_logits = q7_linear(h_next, self.role_head, relu=False)

            if self.role_mode == "continuous":
                role_condition = role_logits
            else:
                # Legacy v1 remains a discrete message-conditioning baseline.
                role_soft = torch.softmax(role_logits, dim=-1) * (127.0 * Q7_SCALE)
                role_hard = F.one_hot(
                    torch.argmax(role_logits, dim=-1), num_classes=role_logits.shape[-1]
                ).to(role_logits.dtype) * (127.0 * Q7_SCALE)
                role_condition = role_soft + (role_hard - role_soft).detach()
            action = self.decode_role(role_logits)
            conditional = self.conditional_head_execution.enabled and not self.training
            message_active = (
                self._scheduled_head_active("message", action.message)
                if conditional
                else None
            )
            task_active = (
                self._scheduled_head_active("task", action.task)
                if conditional
                else None
            )
            msg = self._execute_head(
                "message_head",
                self.msg_head,
                torch.cat([h_next, role_condition], dim=-1),
                message_active,
                qat_q7=True,
                tanh=False,
            )
            task_q7 = self._execute_head(
                "task_head",
                self.task_head,
                h_next,
                task_active,
                qat_q7=True,
                tanh=False,
            )
            return h_next, role_logits, msg, task_q7 * self.task_output_scale

        e = self.sensor_encoder(torch.cat([sensor, sensor_mask], dim=-1))
        a = self.aggregate(mailbox_msg, mailbox_meta)
        delta = self.state_update(torch.cat([h, e, a], dim=-1))
        h_next = torch.tanh(h + delta)
        role_logits = self.role_head(h_next)
        if self.role_mode == "continuous":
            role_condition = role_logits.clamp(-1.0, 1.0)
        else:
            role_condition = torch.softmax(role_logits, dim=-1)
        msg = self._execute_head(
            "message_head",
            self.msg_head,
            torch.cat([h_next, role_condition], dim=-1),
            None,
            qat_q7=False,
            tanh=True,
        )
        task = self._execute_head(
            "task_head",
            self.task_head,
            h_next,
            None,
            qat_q7=False,
            tanh=False,
        )
        return h_next, role_logits, msg, task

    def decode_role(self, role_signal: torch.Tensor) -> RoleActionTensor:
        return self.role_decoder(role_signal)
