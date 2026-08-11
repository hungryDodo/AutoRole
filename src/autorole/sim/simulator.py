from __future__ import annotations

from typing import Dict, Iterator

import numpy as np
import torch

from autorole.data.synthetic import generate_synthetic_batch
from autorole.graph.mailbox import Mailbox
from autorole.graph.topology import build_topology
from autorole.models.cell import AutoRoleCell


class AutoRoleSimulator:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.batch = generate_synthetic_batch(cfg, rng=cfg.get("seed", 0))
        self.topology = build_topology(
            self.batch.positions,
            cfg["graph"]["neighbor_strategy"],
            cfg["graph"]["max_neighbors"],
            cfg["graph"]["radius_m"],
        )
        self.model = AutoRoleCell(cfg).eval()
        n = self.batch.x.shape[1]
        self.h = torch.zeros(1, n, cfg["model"]["hidden_dim"])
        mailbox_neighbors = int(
            cfg.get("hardware", {}).get("max_mailbox_neighbors", cfg["graph"]["max_neighbors"])
        )
        self.mailbox = Mailbox(n, mailbox_neighbors, cfg["model"]["message_dim"])

    def steps(self, count: int) -> Iterator[Dict]:
        for t in range(min(count, self.batch.x.shape[0])):
            x = torch.tensor(self.batch.x[t:t+1], dtype=torch.float32)
            mask = torch.tensor(self.batch.mask[t:t+1], dtype=torch.float32)
            mb = self.mailbox.snapshot()
            msg = torch.tensor(mb.payload[None, ...], dtype=torch.float32)
            slot_count = mb.valid.shape[1]
            slot_fraction = np.broadcast_to(
                np.array([((slot + 1) * 127 // slot_count) / 128.0 for slot in range(slot_count)]),
                mb.valid.shape,
            )
            meta_np = np.stack(
                [
                    mb.valid * (127.0 / 128.0),
                    np.minimum(mb.age * 8, 127) / 128.0,
                    np.full_like(mb.valid, 127.0 / 128.0),
                    slot_fraction,
                ],
                axis=-1,
            )
            meta = torch.tensor(meta_np[None, ...], dtype=torch.float32)
            with torch.no_grad():
                self.h, role_logits, out_msg, task = self.model.forward_step(x, mask, self.h, msg, meta)
            roles = torch.argmax(role_logits, dim=-1).cpu().numpy()[0]
            role_actions = self.model.decode_role(role_logits).gates.cpu().numpy()[0]
            beliefs = torch.softmax(task, dim=-1)[0, :, 1].cpu().numpy()
            self.mailbox.update_from_topology(
                out_msg.cpu().numpy()[0], self.topology.neighbors, sequence=t
            )
            yield {
                "step": t,
                "roles": roles,
                "role_latent": role_logits.cpu().numpy()[0],
                "role_actions": role_actions,
                "beliefs": beliefs,
                "positions": self.batch.positions,
            }
