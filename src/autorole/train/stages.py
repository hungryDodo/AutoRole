from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
torch.set_num_threads(1)
from torch import optim
from tqdm.auto import trange

from autorole.data.synthetic import generate_synthetic_batch
from autorole.graph.topology import build_topology
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import firmware_mailbox_metadata
from autorole.models.teacher import CentralizedTeacher
from autorole.train.losses import distill_loss, event_loss, role_budget_loss


def _make_tensors(cfg: Dict):
    batch = generate_synthetic_batch(cfg, rng=cfg.get("seed", 0))
    x = torch.tensor(batch.x, dtype=torch.float32)
    mask = torch.tensor(batch.mask, dtype=torch.float32)
    y = torch.tensor(batch.event_region, dtype=torch.long)
    topo = build_topology(batch.positions, cfg["graph"]["neighbor_strategy"], cfg["graph"]["max_neighbors"], cfg["graph"]["radius_m"])
    return x, mask, y, topo


def train_teacher(cfg: Dict, epochs: int | None = None, out_path: str | Path = "outputs/stage1_teacher.pt"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    x, _, y, _ = _make_tensors(cfg)
    model = CentralizedTeacher(cfg)
    opt = optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    epochs = int(epochs or cfg["training"]["epochs"])
    for _ in trange(epochs, desc="stage1 teacher"):
        logits = model(x)
        loss = event_loss(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_path)
    return model


def train_student(cfg: Dict, epochs: int | None = None, out_path: str | Path = "outputs/stage2_student.pt"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    x, mask, y, topo = _make_tensors(cfg)
    model = AutoRoleCell(cfg)
    opt = optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    epochs = int(epochs or cfg["training"]["epochs"])
    n = x.shape[1]
    h = torch.zeros(1, n, cfg["model"]["hidden_dim"])
    m = int(cfg.get("hardware", {}).get("max_mailbox_neighbors", cfg["graph"]["max_neighbors"]))
    msg = torch.zeros(1, n, m, cfg["model"]["message_dim"])
    meta = firmware_mailbox_metadata(
        1, n, m, cfg["model"].get("meta_dim", 4), valid_slots=cfg["graph"]["max_neighbors"]
    )
    for _ in trange(epochs, desc="stage2 student"):
        loss = 0.0
        h = h.detach() * 0
        max_steps = int(cfg["training"].get("max_steps_per_epoch", x.shape[0]))
        for t in range(min(x.shape[0], max_steps)):
            h, role_logits, out_msg, task = model.forward_step(x[t:t+1], mask[t:t+1], h, msg, meta)
            loss = loss + event_loss(task, y[t:t+1])
        loss = loss / min(x.shape[0], max_steps)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_path)
    return model


def train_roles(cfg: Dict, epochs: int | None = None, out_path: str | Path = "outputs/stage3_roles.pt"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    x, mask, y, topo = _make_tensors(cfg)
    model = AutoRoleCell(cfg)
    opt = optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    epochs = int(epochs or cfg["training"]["epochs"])
    n = x.shape[1]
    h0 = torch.zeros(1, n, cfg["model"]["hidden_dim"])
    m = int(cfg.get("hardware", {}).get("max_mailbox_neighbors", cfg["graph"]["max_neighbors"]))
    msg = torch.zeros(1, n, m, cfg["model"]["message_dim"])
    meta = firmware_mailbox_metadata(
        1, n, m, cfg["model"].get("meta_dim", 4), valid_slots=cfg["graph"]["max_neighbors"]
    )
    for _ in trange(epochs, desc="stage3 roles"):
        h = h0
        total = 0.0
        max_steps = int(cfg["training"].get("max_steps_per_epoch", x.shape[0]))
        for t in range(min(x.shape[0], max_steps)):
            h, role_logits, out_msg, task = model.forward_step(x[t:t+1], mask[t:t+1], h, msg, meta)
            role_probs = torch.softmax(role_logits, dim=-1)
            total = total + event_loss(task, y[t:t+1]) + 0.05 * role_budget_loss(role_probs)
        total = total / min(x.shape[0], max_steps)
        opt.zero_grad(); total.backward(); opt.step()
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_path)
    return model
