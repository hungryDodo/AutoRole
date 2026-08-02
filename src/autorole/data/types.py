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


def validated_split_info(split: SplitInfo, total_steps: int) -> SplitInfo:
    """Return canonical disjoint train/validation/test indices or fail closed."""

    if (
        isinstance(total_steps, (bool, np.bool_))
        or not isinstance(total_steps, (int, np.integer))
        or int(total_steps) < 0
    ):
        raise ValueError("total_steps must be a non-negative integer")
    total = int(total_steps)
    canonical: dict[str, np.ndarray] = {}
    owner = np.full(total, -1, dtype=np.int8)
    names = ("train", "val", "test")
    for split_id, name in enumerate(names):
        raw = np.asarray(getattr(split, name))
        if raw.ndim != 1 or (
            raw.size and not np.issubdtype(raw.dtype, np.integer)
        ):
            raise ValueError(f"split {name!r} must be a one-dimensional integer array")
        values = np.sort(raw.astype(np.int64, copy=True))
        if np.any(values < 0) or np.any(values >= total):
            raise ValueError(f"split {name!r} contains out-of-range indices")
        if values.size > 1 and np.any(values[1:] == values[:-1]):
            raise ValueError(f"split {name!r} contains duplicate indices")
        overlap = owner[values] if values.size else np.empty(0, dtype=np.int8)
        if np.any(overlap >= 0):
            position = int(np.flatnonzero(overlap >= 0)[0])
            value = int(values[position])
            previous = names[int(overlap[position])]
            raise ValueError(
                f"train/val/test indices overlap at {value}: {previous} and {name}"
            )
        owner[values] = split_id
        canonical[name] = values
    return SplitInfo(**canonical)


@dataclass
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray
    channel_names: List[str]
    contract: Dict[str, Any] = field(default_factory=dict)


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

    def fit_normalization(
        self,
        *,
        method: str = "standard_zscore",
        percentile: float = 99.9,
        q7_target: float = 0.95,
    ) -> NormalizationStats:
        """Fit train-only normalization, optionally reserving Q7 headroom."""

        if method not in {"standard_zscore", "q7_robust_symmetric"}:
            raise ValueError(f"unsupported normalization method: {method!r}")
        if method == "q7_robust_symmetric" and not (
            50.0 <= float(percentile) <= 100.0
            and 0.0 < float(q7_target) <= 127.0 / 128.0
        ):
            raise ValueError(
                "Q7 robust normalization requires percentile in [50, 100] "
                "and q7_target in (0, 127/128]"
            )
        split = validated_split_info(
            self.split or self.chronological_split(), int(self.x.shape[0])
        )
        train_x = self.x[split.train]
        train_m = self.mask[split.train].astype(bool)
        means = np.zeros((self.x.shape[-1],), dtype=np.float32)
        stds = np.ones((self.x.shape[-1],), dtype=np.float32)
        for c in range(self.x.shape[-1]):
            vals = train_x[..., c][train_m[..., c]]
            if vals.size:
                means[c] = float(np.mean(vals))
                stds[c] = float(np.std(vals) + 1e-6)
                if method == "q7_robust_symmetric":
                    robust_denominator = float(
                        np.percentile(np.abs(vals - means[c]), float(percentile))
                        / float(q7_target)
                    )
                    stds[c] = max(stds[c], robust_denominator, 1e-6)
        contract: Dict[str, Any] = {
            "method": method,
            "fit_split": "train_only",
        }
        if method == "q7_robust_symmetric":
            contract.update(
                {
                    "absolute_percentile": float(percentile),
                    "q7_target": float(q7_target),
                    "representable_range": [-1.0, 127.0 / 128.0],
                }
            )
        self.normalization = NormalizationStats(
            means, stds, list(self.channel_names), contract
        )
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
    split = validated_split_info(
        data.split or data.chronological_split(), int(data.x.shape[0])
    )
    norm = data.normalization or data.fit_normalization()
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "x": data.x.astype(np.float32),
        "mask": data.mask.astype(np.float32),
        "timestamps": np.asarray(data.timestamps),
        "node_ids": np.asarray(data.node_ids, dtype=object),
        "channel_names": np.asarray(data.channel_names, dtype=object),
        "split__train": split.train,
        "split__val": split.val,
        "split__test": split.test,
    }
    if data.coords is not None:
        arrays["coords"] = data.coords.astype(np.float32)
    if data.edge_index is not None:
        arrays["edge_index"] = data.edge_index.astype(np.int64)
    if data.edge_weight is not None:
        arrays["edge_weight"] = data.edge_weight.astype(np.float32)
    for name, arr in data.labels.items():
        arrays[f"label__{name}"] = arr
    data_path = out_dir / "data.npz"
    data_temporary = data_path.with_suffix(".npz.tmp")
    with data_temporary.open("wb") as destination:
        np.savez_compressed(destination, **arrays)
    data_temporary.replace(data_path)

    meta = {
        "metadata": _jsonify(data.metadata),
        "split": {
            "storage": "npz_arrays_v1",
            "counts": {
                "train": int(split.train.size),
                "val": int(split.val.size),
                "test": int(split.test.size),
            },
        },
        "normalization": {
            "mean": norm.mean.tolist(),
            "std": norm.std.tolist(),
            "channel_names": norm.channel_names,
            "contract": _jsonify(norm.contract),
        },
    }
    metadata_path = out_dir / "metadata.json"
    metadata_temporary = metadata_path.with_suffix(".json.tmp")
    metadata_temporary.write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    metadata_temporary.replace(metadata_path)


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
        split_meta = meta["split"]
        if split_meta.get("storage") == "npz_arrays_v1":
            names = ("train", "val", "test")
            missing = [name for name in names if f"split__{name}" not in raw.files]
            if missing:
                raise ValueError(f"processed data is missing split arrays: {missing}")
            declared_counts = split_meta.get("counts")
            if not isinstance(declared_counts, dict):
                raise ValueError("processed split counts must be a mapping")
            split_arrays = {
                name: np.asarray(raw[f"split__{name}"])
                for name in names
            }
            mismatched = [
                name
                for name in names
                if declared_counts.get(name) != int(split_arrays[name].size)
            ]
            if mismatched:
                raise ValueError(
                    f"processed split array counts do not match metadata: {mismatched}"
                )
        elif "storage" in split_meta:
            raise ValueError(f"unsupported processed split storage: {split_meta['storage']!r}")
        else:
            split_arrays = {
                name: np.asarray(split_meta.get(name, []))
                for name in ("train", "val", "test")
            }
        data.split = validated_split_info(
            SplitInfo(
                train=split_arrays["train"],
                val=split_arrays["val"],
                test=split_arrays["test"],
            ),
            int(data.x.shape[0]),
        )
    if "normalization" in meta:
        n = meta["normalization"]
        contract = n.get("contract")
        if contract is None:
            contract = {
                "method": "standard_zscore_legacy_metadata",
                "fit_split": "train_only",
            }
        data.normalization = NormalizationStats(
            mean=np.asarray(n.get("mean", []), dtype=np.float32),
            std=np.asarray(n.get("std", []), dtype=np.float32),
            channel_names=list(n.get("channel_names", data.channel_names)),
            contract=dict(contract),
        )
    return data.normalized_copy() if normalize else data
