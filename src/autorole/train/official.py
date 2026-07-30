from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict

import csv
import subprocess
import torch
import torch.nn.functional as F

from autorole.data.types import load_sensor_graph
from autorole.experiment.manifest import write_run_manifest
from autorole.models.cell import AutoRoleCell
from autorole.models.quant import firmware_mailbox_metadata
from autorole.models.teacher import CentralizedTeacher
from autorole.tasks.event_injection import inject_event_on_background
from autorole.tasks.masked_reconstruction import make_masked_reconstruction
from autorole.train.losses import event_loss, role_budget_loss
from autorole.train.precision import resolve_training_precision


def _write_metrics(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for row in rows for k in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _cfg_for_data(cfg: Dict, data, task: str) -> Dict:
    out = deepcopy(cfg)
    out.setdefault("data", {})["num_nodes"] = len(data.node_ids)
    out.setdefault("model", {})["sensor_dim"] = int(data.x.shape[-1])
    if task == "masked_field_reconstruction":
        out["model"]["task_dim"] = int(data.x.shape[-1])
    else:
        out["model"]["task_dim"] = 2
    return out


def _make_task_arrays(data, cfg: Dict, task: str):
    if task == "masked_field_reconstruction":
        sample = make_masked_reconstruction(
            data,
            mask_ratio=float(cfg.get("experiment", {}).get("mask_ratio", 0.2)),
            seed=int(cfg.get("seed", 0)),
        )
        return sample["input"], sample["input_mask"], sample["target"], sample["target_mask"], "regression"
    if task == "event_on_real_background" and "event" not in data.labels:
        data = inject_event_on_background(
            data,
            sigma=float(cfg.get("experiment", {}).get("event_sigma", 3.0)),
            amplitude=float(cfg.get("experiment", {}).get("event_amplitude", 2.0)),
            seed=int(cfg.get("seed", 0)),
        )
    if "event" not in data.labels:
        vals = data.x[..., -1]
        labels = (vals > vals.mean()).astype("int64")
    else:
        labels = data.labels["event"].astype("int64")
    return data.x, data.mask, labels, None, "classification"


def _loss(pred: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor | None, mode: str) -> torch.Tensor:
    if mode == "classification":
        return event_loss(pred, target)
    assert target_mask is not None
    denom = target_mask.sum().clamp_min(1.0)
    return (((pred - target) ** 2) * target_mask).sum() / denom


def train_official_stage(
    stage: str,
    cfg: Dict,
    processed: str,
    out: str,
    *,
    task: str,
    method: str,
    seed: int,
    epochs: int,
    max_steps: int | None,
    device: str,
    run_kind: str = "exploratory",
    paper_eligible: bool = False,
) -> list[dict]:
    torch.manual_seed(int(seed))
    data = load_sensor_graph(processed)
    cfg = _cfg_for_data(cfg, data, task)
    cfg["seed"] = int(seed)
    x_np, mask_np, target_np, target_mask_np, mode = _make_task_arrays(data, cfg, task)
    steps = min(int(max_steps or x_np.shape[0]), int(x_np.shape[0]))
    batch_size = int(cfg.get("training", {}).get("batch_size", 8))
    lr = float(cfg.get("training", {}).get("learning_rate", 1e-3))
    precision = resolve_training_precision(cfg, device)
    scaler = precision.scaler()

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = torch.tensor(x_np[:steps], dtype=torch.float32, device=device)
    mask = torch.tensor(mask_np[:steps], dtype=torch.float32, device=device)
    if mode == "classification":
        target = torch.tensor(target_np[:steps], dtype=torch.long, device=device)
        target_mask = None
    else:
        target = torch.tensor(target_np[:steps], dtype=torch.float32, device=device)
        target_mask = torch.tensor(target_mask_np[:steps], dtype=torch.float32, device=device)

    rows: list[dict] = []
    if stage == "teacher":
        model = CentralizedTeacher(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(int(epochs)):
            total = 0.0
            count = 0
            for start in range(0, steps, batch_size):
                end = min(start + batch_size, steps)
                with precision.autocast():
                    pred = model(x[start:end])
                    loss = _loss(pred, target[start:end], None if target_mask is None else target_mask[start:end], mode)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += float(loss.detach().cpu())
                count += 1
            rows.append({"epoch": epoch, "loss": total / max(count, 1), "steps": steps})
        ckpt_name = "teacher.pt"
    else:
        model = AutoRoleCell(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        n = len(data.node_ids)
        graph_slots = int(cfg.get("graph", {}).get("max_neighbors", 4))
        m = int(cfg.get("hardware", {}).get("max_mailbox_neighbors", graph_slots))
        chunk = int(cfg.get("training", {}).get("sequence_chunk", 16))
        ckpt_name = "student.pt" if stage == "student" else "autorole.pt"
        for epoch in range(int(epochs)):
            h = torch.zeros(1, n, cfg["model"]["hidden_dim"], device=device)
            msg = torch.zeros(1, n, m, cfg["model"]["message_dim"], device=device)
            meta = firmware_mailbox_metadata(
                1,
                n,
                m,
                cfg["model"].get("meta_dim", 4),
                valid_slots=graph_slots,
                device=device,
            )
            total = 0.0
            count = 0
            for start in range(0, steps, chunk):
                opt.zero_grad()
                h = h.detach()
                end = min(start + chunk, steps)
                with precision.autocast():
                    loss_sum = 0.0
                    for t in range(start, end):
                        h, role_logits, out_msg, pred = model.forward_step(x[t : t + 1], mask[t : t + 1], h, msg, meta)
                        loss_t = _loss(pred, target[t : t + 1], None if target_mask is None else target_mask[t : t + 1], mode)
                        if stage == "autorole":
                            loss_t = loss_t + 0.05 * role_budget_loss(torch.softmax(role_logits, dim=-1))
                        loss_sum = loss_sum + loss_t
                        msg = out_msg.detach().unsqueeze(2).repeat(1, 1, m, 1)
                    loss = loss_sum / max(end - start, 1)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += float(loss.detach().cpu())
                count += 1
            rows.append({"epoch": epoch, "loss": total / max(count, 1), "steps": steps})

    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / ckpt_name)
    metrics_path = out_dir / "metrics.csv"
    _write_metrics(metrics_path, rows)
    write_run_manifest(
        out_dir,
        {
            "run_kind": run_kind,
            "paper_eligible": bool(paper_eligible and run_kind == "official"),
            "stage": stage,
            "method": method,
            "task": task,
            "seed": int(seed),
            "processed": str(processed),
            "metrics": str(metrics_path),
            "checkpoint": str(out_dir / ckpt_name),
            "dataset": data.metadata.get("dataset"),
            "steps": int(steps),
            "epochs": int(epochs),
            "device": str(device),
            "precision_requested": precision.requested,
            "precision_effective": precision.effective,
            "loss_mode": mode,
            "git_commit": _git_commit(),
        },
    )
    return rows
