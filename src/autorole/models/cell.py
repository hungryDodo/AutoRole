from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from autorole.models.quant import Q7_SCALE, fake_quant_q7, fake_trunc_q7, q7_linear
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
        if self.role_mode == "continuous" and role_latent_dim != role_count:
            raise ValueError(
                "continuous role_latent_dim must equal role_count in the legacy export-compatible cell"
            )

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
        self.msg_head = nn.Linear(self.hidden_dim + role_count, self.message_dim)
        self.task_head = nn.Linear(self.hidden_dim, self.task_dim)
        self.role_decoder = build_role_decoder(cfg)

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

    def forward_step(self, sensor, sensor_mask, h, mailbox_msg, mailbox_meta) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
            msg = q7_linear(
                torch.cat([h_next, role_condition], dim=-1), self.msg_head, relu=False
            )
            task = q7_linear(h_next, self.task_head, relu=False)
            return h_next, role_logits, msg, task

        e = self.sensor_encoder(torch.cat([sensor, sensor_mask], dim=-1))
        a = self.aggregate(mailbox_msg, mailbox_meta)
        delta = self.state_update(torch.cat([h, e, a], dim=-1))
        h_next = torch.tanh(h + delta)
        role_logits = self.role_head(h_next)
        if self.role_mode == "continuous":
            role_condition = role_logits.clamp(-1.0, 1.0)
        else:
            role_condition = torch.softmax(role_logits, dim=-1)
        msg = torch.tanh(self.msg_head(torch.cat([h_next, role_condition], dim=-1)))
        task = self.task_head(h_next)
        return h_next, role_logits, msg, task

    def decode_role(self, role_signal: torch.Tensor) -> RoleActionTensor:
        return self.role_decoder(role_signal)
