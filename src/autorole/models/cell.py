from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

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
        se = int(m.get("sensor_embed_dim", 16))
        me = int(m.get("msg_embed_dim", 16))
        role_count = int(m.get("role_count", 5))
        role_latent_dim = int(m.get("role_latent_dim", role_count))
        self.role_mode = cfg.get("roles", {}).get("mode", "legacy_discrete")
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
        self.state_update = nn.Sequential(
            nn.Linear(self.hidden_dim + se + agg_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.role_head = nn.Linear(self.hidden_dim, role_count)
        self.msg_head = nn.Linear(self.hidden_dim + role_count, self.message_dim)
        self.task_head = nn.Linear(self.hidden_dim, self.task_dim)
        self.role_decoder = build_role_decoder(cfg)

    def aggregate(self, mailbox_msg: torch.Tensor, mailbox_meta: torch.Tensor) -> torch.Tensor:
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
