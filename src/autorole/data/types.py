from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
import numpy as np


@dataclass
class SplitInfo:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


@dataclass
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray
    channel_names: List[str]


@dataclass
class SensorGraphData:
    x: np.ndarray
    mask: np.ndarray
    timestamps: np.ndarray
    node_ids: List[str]
    channel_names: List[str]
    coords: Optional[np.ndarray] = None
    edge_index: Optional[np.ndarray] = None
    edge_weight: Optional[np.ndarray] = None
    labels: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    split: Optional[SplitInfo] = None
    normalization: Optional[NormalizationStats] = None

    def chronological_split(self, train_fraction: float = 0.7, val_fraction: float = 0.15) -> SplitInfo:
        t = int(self.x.shape[0])
        train_end = max(1, int(t * train_fraction))
        val_end = max(train_end + 1, int(t * (train_fraction + val_fraction))) if t > 2 else train_end
        val_end = min(val_end, t)
        self.split = SplitInfo(
            train=np.arange(0, train_end, dtype=np.int64),
            val=np.arange(train_end, val_end, dtype=np.int64),
            test=np.arange(val_end, t, dtype=np.int64),
        )
        return self.split

    def fit_normalization(self) -> NormalizationStats:
        split = self.split or self.chronological_split()
        train_x = self.x[split.train]
        train_m = self.mask[split.train].astype(bool)
        means = np.zeros((self.x.shape[-1],), dtype=np.float32)
        stds = np.ones((self.x.shape[-1],), dtype=np.float32)
        for c in range(self.x.shape[-1]):
            vals = train_x[..., c][train_m[..., c]]
            if vals.size:
                means[c] = float(np.mean(vals))
                stds[c] = float(np.std(vals) + 1e-6)
        self.normalization = NormalizationStats(means, stds, list(self.channel_names))
        return self.normalization

    def normalized_copy(self) -> "SensorGraphData":
        stats = self.normalization or self.fit_normalization()
        x = (self.x - stats.mean.reshape(1, 1, -1)) / stats.std.reshape(1, 1, -1)
        x = np.where(self.mask > 0, x, 0.0).astype(np.float32)
        out = SensorGraphData(
            x=x,
            mask=self.mask.astype(np.float32),
            timestamps=self.timestamps,
            node_ids=list(self.node_ids),
            channel_names=list(self.channel_names),
            coords=None if self.coords is None else self.coords.astype(np.float32),
            edge_index=None if self.edge_index is None else self.edge_index.astype(np.int64),
            edge_weight=None if self.edge_weight is None else self.edge_weight.astype(np.float32),
            labels={k: v.copy() for k, v in self.labels.items()},
            metadata=dict(self.metadata),
            split=self.split,
            normalization=stats,
        )
        return out


def _jsonify(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    return value


def save_sensor_graph(data: SensorGraphData, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "x": data.x.astype(np.float32),
        "mask": data.mask.astype(np.float32),
        "timestamps": np.asarray(data.timestamps),
        "node_ids": np.asarray(data.node_ids, dtype=object),
        "channel_names": np.asarray(data.channel_names, dtype=object),
    }
    if data.coords is not None:
        arrays["coords"] = data.coords.astype(np.float32)
    if data.edge_index is not None:
        arrays["edge_index"] = data.edge_index.astype(np.int64)
    if data.edge_weight is not None:
        arrays["edge_weight"] = data.edge_weight.astype(np.float32)
    for name, arr in data.labels.items():
        arrays[f"label__{name}"] = arr
    np.savez_compressed(out_dir / "data.npz", **arrays)

    split = data.split or data.chronological_split()
    norm = data.normalization or data.fit_normalization()
    meta = {
        "metadata": _jsonify(data.metadata),
        "split": {
            "train": split.train.tolist(),
            "val": split.val.tolist(),
            "test": split.test.tolist(),
        },
        "normalization": {
            "mean": norm.mean.tolist(),
            "std": norm.std.tolist(),
            "channel_names": norm.channel_names,
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def load_sensor_graph(path: str | Path, normalize: bool = True) -> SensorGraphData:
    path = Path(path)
    npz_path = path if path.suffix == ".npz" else path / "data.npz"
    raw = np.load(npz_path, allow_pickle=True)
    meta_path = npz_path.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    labels = {k.removeprefix("label__"): raw[k] for k in raw.files if k.startswith("label__")}
    data = SensorGraphData(
        x=raw["x"].astype(np.float32),
        mask=raw["mask"].astype(np.float32),
        timestamps=raw["timestamps"],
        node_ids=[str(x) for x in raw["node_ids"].tolist()],
        channel_names=[str(x) for x in raw["channel_names"].tolist()],
        coords=raw["coords"].astype(np.float32) if "coords" in raw.files else None,
        edge_index=raw["edge_index"].astype(np.int64) if "edge_index" in raw.files else None,
        edge_weight=raw["edge_weight"].astype(np.float32) if "edge_weight" in raw.files else None,
        labels=labels,
        metadata=meta.get("metadata", {}),
    )
    if "split" in meta:
        data.split = SplitInfo(
            train=np.asarray(meta["split"].get("train", []), dtype=np.int64),
            val=np.asarray(meta["split"].get("val", []), dtype=np.int64),
            test=np.asarray(meta["split"].get("test", []), dtype=np.int64),
        )
    if "normalization" in meta:
        n = meta["normalization"]
        data.normalization = NormalizationStats(
            mean=np.asarray(n.get("mean", []), dtype=np.float32),
            std=np.asarray(n.get("std", []), dtype=np.float32),
            channel_names=list(n.get("channel_names", data.channel_names)),
        )
    return data.normalized_copy() if normalize else data
