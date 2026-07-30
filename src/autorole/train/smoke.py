from __future__ import annotations

from pathlib import Path
from typing import Dict

import csv
from copy import deepcopy
import torch

from autorole.data.types import load_sensor_graph
from autorole.experiment.manifest import require_smoke_path, write_run_manifest
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import firmware_mailbox_metadata
from autorole.models.teacher import CentralizedTeacher
from autorole.train.losses import event_loss, role_budget_loss


def _write_metric(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _event_labels(data, steps: int):
    if "event" in data.labels:
        return torch.tensor(data.labels["event"][:steps], dtype=torch.long)
    # Synthetic reconstruction configs may not have labels; use high last-channel value as smoke label.
    vals = data.x[:steps, :, -1]
    return torch.tensor(vals > vals.mean(), dtype=torch.long)


def train_smoke(stage: str, cfg: Dict, processed: str, out: str, max_batches: int = 2, device: str = "cpu"):
    require_smoke_path(out)
    data = load_sensor_graph(processed)
    cfg = deepcopy(cfg)
    cfg.setdefault("data", {})["num_nodes"] = len(data.node_ids)
    cfg.setdefault("model", {})["sensor_dim"] = int(data.x.shape[-1])
    steps = min(max_batches, data.x.shape[0])
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = torch.tensor(data.x[:steps], dtype=torch.float32, device=device)
    mask = torch.tensor(data.mask[:steps], dtype=torch.float32, device=device)
    y = _event_labels(data, steps).to(device)
    rows = []
    if stage == "teacher":
        model = CentralizedTeacher(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
        for step in range(steps):
            logits = model(x[step : step + 1])
            loss = event_loss(logits, y[step : step + 1])
            opt.zero_grad(); loss.backward(); opt.step()
            rows.append({"step": step, "loss": float(loss.detach().cpu())})
    else:
        model = AutoRoleCell(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["learning_rate"]))
        h = torch.zeros(1, len(data.node_ids), cfg["model"]["hidden_dim"], device=device)
        graph_slots = int(cfg["graph"]["max_neighbors"])
        m = int(cfg.get("hardware", {}).get("max_mailbox_neighbors", graph_slots))
        msg = torch.zeros(1, len(data.node_ids), m, cfg["model"]["message_dim"], device=device)
        meta = firmware_mailbox_metadata(
            1,
            len(data.node_ids),
            m,
            cfg["model"].get("meta_dim", 4),
            valid_slots=graph_slots,
            device=device,
        )
        for step in range(steps):
            h, role_logits, out_msg, task = model.forward_step(x[step : step + 1], mask[step : step + 1], h.detach(), msg, meta)
            loss = event_loss(task, y[step : step + 1])
            if stage == "autorole":
                loss = loss + 0.05 * role_budget_loss(torch.softmax(role_logits, dim=-1))
            opt.zero_grad(); loss.backward(); opt.step()
            msg = out_msg.detach().unsqueeze(2).repeat(1, 1, m, 1)
            rows.append({"step": step, "loss": float(loss.detach().cpu())})
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / f"{stage}.pt")
    _write_metric(out_dir / "metrics.csv", rows)
    write_run_manifest(
        out_dir,
        {
            "run_kind": "smoke",
            "paper_eligible": False,
            "stage": stage,
            "processed": str(processed),
            "dataset": data.metadata.get("dataset"),
            "max_batches": int(max_batches),
            "device": str(device),
            "config_experiment": cfg.get("experiment", {}).get("name"),
            "note": "Disposable pipeline check. Do not use in paper statistics.",
        },
    )
    return rows
