"""Fingerprint and parent-validation helpers for staged training."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    import torch


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def processed_fingerprint(processed: str | Path) -> str:
    path = Path(processed)
    npz = path if path.suffix == ".npz" else path / "data.npz"
    if not npz.is_file():
        raise FileNotFoundError(npz)
    metadata = npz.parent / "metadata.json"
    paths = [npz]
    if metadata.is_file():
        paths.append(metadata)
    return _fingerprint_files(paths)


def split_fingerprint(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype="<i8")
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def config_fingerprint(cfg: dict) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chain_fingerprint(cfg: dict, *, task: str, seed: int) -> str:
    """Hash all cross-stage settings while normalizing deliberate stage switches."""
    stable = deepcopy(cfg)
    stable.setdefault("roles", {})["mode"] = "stage_managed"
    stable.setdefault("model", {})["quantization"] = {"mode": "stage_managed"}
    conditional = stable["model"].get("conditional_head_execution")
    if isinstance(conditional, dict):
        conditional["mode"] = "stage_managed"
    stable["seed"] = int(seed)
    return config_fingerprint({"config": stable, "task": str(task)})


def load_parent_checkpoint(
    path: str | Path | None,
    *,
    expected_stage: str,
    data_fingerprint: str,
    split_id: str,
    chain_id: str,
    device: str,
) -> tuple[dict, str, Path]:
    if path is None:
        raise ValueError(f"{expected_stage} parent checkpoint is required")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    import torch
    payload = torch.load(source, map_location=device, weights_only=False)
    if payload.get("stage") != expected_stage:
        raise ValueError(
            f"expected {expected_stage} checkpoint, found {payload.get('stage')!r}"
        )
    if payload.get("data_fingerprint") != data_fingerprint:
        raise ValueError("parent checkpoint data fingerprint does not match current processed data")
    if payload.get("split_id") != split_id:
        raise ValueError("parent checkpoint split fingerprint does not match current train split")
    if payload.get("chain_id") != chain_id:
        raise ValueError("parent checkpoint task/seed/config chain fingerprint does not match")
    if "model" not in payload or "cfg" not in payload:
        raise ValueError("parent checkpoint is missing model or cfg")
    return payload, sha256_file(source), source


def save_stage_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    cfg: dict,
    stage: str,
    data_fingerprint: str,
    split_id: str,
    chain_id: str,
    task: str,
    seed: int,
    parent_checkpoint: str | None,
    parent_sha256: str | None,
    initialization_parent: dict | None = None,
    checkpoint_selection: dict | None = None,
) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "cfg": cfg,
        "stage": stage,
        "data_fingerprint": data_fingerprint,
        "split_id": split_id,
        "chain_id": chain_id,
        "task": str(task),
        "seed": int(seed),
        "config_fingerprint": config_fingerprint(cfg),
        "parent_checkpoint": parent_checkpoint,
        "parent_sha256": parent_sha256,
    }
    if initialization_parent is not None:
        payload["initialization_parent"] = initialization_parent
    if checkpoint_selection is not None:
        payload["checkpoint_selection"] = checkpoint_selection
    import torch
    torch.save(payload, destination)
    return sha256_file(destination)


__all__ = [
    "config_fingerprint",
    "chain_fingerprint",
    "load_parent_checkpoint",
    "processed_fingerprint",
    "save_stage_checkpoint",
    "sha256_file",
    "split_fingerprint",
]
