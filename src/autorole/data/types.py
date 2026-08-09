from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import hashlib
import json
import numpy as np


NORMALIZATION_SCHEMA = "autorole.normalization"
NORMALIZATION_SCHEMA_VERSION = 1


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


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_sha256(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype="<i8")
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def normalization_transform_sha256(stats: NormalizationStats) -> str:
    contract = dict(stats.contract)
    contract.pop("transform_sha256", None)
    return _canonical_sha256(
        {
            "channel_names": list(stats.channel_names),
            "mean": [float(value) for value in stats.mean],
            "denominator": [float(value) for value in stats.std],
            "contract": contract,
        }
    )


def seal_normalization_stats(stats: NormalizationStats) -> NormalizationStats:
    stats.contract["transform_sha256"] = normalization_transform_sha256(stats)
    return stats


def validated_normalization_stats(
    stats: NormalizationStats,
    channel_names: List[str],
    *,
    split: Optional[SplitInfo] = None,
    metadata: Optional[Dict[str, Any]] = None,
    data_shape: Optional[tuple[int, ...]] = None,
) -> NormalizationStats:
    """Validate executable normalization arrays and their bound contract."""

    names = [str(name) for name in channel_names]
    means = np.asarray(stats.mean, dtype=np.float32)
    denominators = np.asarray(stats.std, dtype=np.float32)
    if (
        means.shape != (len(names),)
        or denominators.shape != (len(names),)
        or list(stats.channel_names) != names
        or len(set(names)) != len(names)
    ):
        raise ValueError("normalization arrays must match ordered channel names")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(denominators)):
        raise ValueError("normalization arrays must be finite")
    if np.any(denominators <= 0):
        raise ValueError("normalization denominators must be positive")
    contract = stats.contract
    if not isinstance(contract, dict):
        raise ValueError("normalization contract must be a mapping")
    if contract.get("method") != "mixed_q7_semantic":
        return stats
    if (
        contract.get("schema") != NORMALIZATION_SCHEMA
        or contract.get("schema_version") != NORMALIZATION_SCHEMA_VERSION
    ):
        raise ValueError("mixed normalization schema is unsupported")
    semantics = contract.get("channel_semantics")
    expected_names = [entry.get("name") for entry in semantics or []]
    kinds = [entry.get("kind") for entry in semantics or []]
    if expected_names != names or any(
        kind not in {"analogue", "binary_digital"} for kind in kinds
    ):
        raise ValueError("mixed normalization channel semantics are inconsistent")
    digital = contract.get("digital_transform")
    if digital != {
        "method": "fixed_binary_centered",
        "raw_domain": [0, 1],
        "center": 0.5,
        "denominator": 1.0,
        "q7_codes": [-64, 64],
    }:
        raise ValueError("mixed normalization digital transform is unsupported")
    for index, kind in enumerate(kinds):
        if kind == "binary_digital" and (
            float(means[index]) != 0.5 or float(denominators[index]) != 1.0
        ):
            raise ValueError("binary normalization arrays disagree with their contract")
    semantic_payload = contract.get("semantic_schema")
    if semantic_payload is not None and contract.get(
        "semantic_schema_sha256"
    ) != _canonical_sha256(semantic_payload):
        raise ValueError("normalization semantic schema SHA-256 mismatch")
    if split is not None and contract.get("train_split_sha256") != _split_sha256(
        split.train
    ):
        raise ValueError("normalization train split SHA-256 mismatch")
    declared = contract.get("transform_sha256")
    if declared != normalization_transform_sha256(stats):
        raise ValueError("normalization transform SHA-256 mismatch")
    profile = contract.get("profile")
    source = metadata.get("source") if isinstance(metadata, dict) else None
    metropt_metadata = (
        isinstance(metadata, dict) and metadata.get("dataset") == "uci_metropt3_apu"
    )
    possible_metropt = (
        profile == "metropt3_semantics_q7_v1"
        or metropt_metadata
        or data_shape == (1_516_948, 1, 15)
    )
    if possible_metropt:
        from autorole.data.metropt3 import (
            ARCHIVE_SHA256,
            CHANNELS as METROPT_CHANNELS,
            OFFICIAL_DATA_SHAPE,
            validate_metropt3_semantic_contract,
        )

        metropt_shape = names == list(METROPT_CHANNELS) and data_shape == OFFICIAL_DATA_SHAPE
        official_metadata = (
            metropt_metadata
            and isinstance(source, dict)
            and source.get("archive_sha256") == ARCHIVE_SHA256
        )
        if profile == "metropt3_semantics_q7_v1" or official_metadata or metropt_shape:
            validate_metropt3_semantic_contract(
                contract, names, metadata, data_shape
            )
    return stats


def _validate_sensor_arrays(
    x: np.ndarray, mask: np.ndarray, channel_names: List[str]
) -> None:
    if (
        x.ndim != 3
        or mask.shape != x.shape
        or x.shape[-1] != len(channel_names)
        or len(set(channel_names)) != len(channel_names)
    ):
        raise ValueError("sensor values, mask, and channel names are inconsistent")
    if not np.all(np.isfinite(mask)) or np.any((mask != 0.0) & (mask != 1.0)):
        raise ValueError("sensor mask must contain finite binary 0/1 values")
    if not np.all(np.isfinite(x[mask.astype(bool)])):
        raise ValueError("observed sensor values must be finite")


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
        channel_semantics: Optional[Dict[str, str]] = None,
        normalization_profile: Optional[str] = None,
        contract_extensions: Optional[Dict[str, Any]] = None,
    ) -> NormalizationStats:
        """Fit train-only normalization, optionally reserving Q7 headroom."""

        _validate_sensor_arrays(self.x, self.mask, self.channel_names)
        supported = {
            "standard_zscore",
            "q7_robust_symmetric",
            "mixed_q7_semantic",
        }
        if method not in supported:
            raise ValueError(f"unsupported normalization method: {method!r}")
        q7_method = method in {"q7_robust_symmetric", "mixed_q7_semantic"}
        if q7_method and not (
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
        semantics: list[dict[str, str]] | None = None
        kinds: list[str] | None = None
        if method == "mixed_q7_semantic":
            declared = dict(channel_semantics or {})
            if set(declared) != set(self.channel_names) or len(declared) != len(
                self.channel_names
            ):
                raise ValueError(
                    "mixed normalization semantics must exactly cover channel names"
                )
            kinds = [str(declared[name]) for name in self.channel_names]
            if any(kind not in {"analogue", "binary_digital"} for kind in kinds):
                raise ValueError(
                    "mixed normalization kinds must be analogue or binary_digital"
                )
            semantics = [
                {"name": str(name), "kind": kind}
                for name, kind in zip(self.channel_names, kinds, strict=True)
            ]
        means = np.zeros((self.x.shape[-1],), dtype=np.float32)
        stds = np.ones((self.x.shape[-1],), dtype=np.float32)
        for c in range(self.x.shape[-1]):
            if kinds is not None and kinds[c] == "binary_digital":
                observed = self.x[..., c][self.mask[..., c].astype(bool)]
                if np.any((observed != 0.0) & (observed != 1.0)):
                    raise ValueError(
                        f"binary_digital channel {self.channel_names[c]!r} "
                        "contains a finite observed value outside {0, 1}"
                    )
                means[c] = 0.5
                stds[c] = 1.0
                continue
            vals = train_x[..., c][train_m[..., c]]
            if vals.size:
                means[c] = float(np.mean(vals))
                stds[c] = float(np.std(vals) + 1e-6)
                if q7_method:
                    robust_denominator = float(
                        np.percentile(np.abs(vals - means[c]), float(percentile))
                        / float(q7_target)
                    )
                    stds[c] = max(stds[c], robust_denominator, 1e-6)
        contract: Dict[str, Any] = {
            "method": method,
            "fit_split": "train_only",
        }
        if q7_method:
            contract.update(
                {
                    "absolute_percentile": float(percentile),
                    "q7_target": float(q7_target),
                    "representable_range": [-1.0, 127.0 / 128.0],
                }
            )
        if semantics is not None:
            contract.update(
                {
                    "schema": NORMALIZATION_SCHEMA,
                    "schema_version": NORMALIZATION_SCHEMA_VERSION,
                    "profile": normalization_profile
                    or "mixed_analogue_binary_q7_v1",
                    "channel_semantics": semantics,
                    "train_split_sha256": _split_sha256(split.train),
                    "analogue_transform": {
                        "method": "train_mean_q7_robust_symmetric",
                        "absolute_percentile": float(percentile),
                        "q7_target": float(q7_target),
                    },
                    "digital_transform": {
                        "method": "fixed_binary_centered",
                        "raw_domain": [0, 1],
                        "center": 0.5,
                        "denominator": 1.0,
                        "q7_codes": [-64, 64],
                    },
                    "missing_policy": "normalized_zero_with_separate_zero_mask",
                    "unseen_binary_state_policy": (
                        "preserve_canonical_value_without_refitting"
                    ),
                }
            )
            extensions = dict(contract_extensions or {})
            allowed_extensions = {
                "semantic_schema",
                "semantic_schema_sha256",
                "semantic_source",
            }
            if set(extensions) - allowed_extensions:
                raise ValueError("unsupported mixed normalization contract extension")
            contract.update(extensions)
        self.normalization = NormalizationStats(
            means, stds, list(self.channel_names), contract
        )
        if method == "mixed_q7_semantic":
            seal_normalization_stats(self.normalization)
            validated_normalization_stats(
                self.normalization,
                self.channel_names,
                split=split,
                metadata=self.metadata,
                data_shape=tuple(self.x.shape),
            )
        return self.normalization

    def normalized_copy(self) -> "SensorGraphData":
        _validate_sensor_arrays(self.x, self.mask, self.channel_names)
        stats = self.normalization or self.fit_normalization()
        validated_normalization_stats(
            stats,
            self.channel_names,
            split=self.split,
            metadata=self.metadata,
            data_shape=tuple(self.x.shape),
        )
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
    validated_normalization_stats(
        norm,
        data.channel_names,
        split=split,
        metadata=data.metadata,
        data_shape=tuple(data.x.shape),
    )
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
    _validate_sensor_arrays(data.x, data.mask, data.channel_names)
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
        validated_normalization_stats(
            data.normalization,
            data.channel_names,
            split=data.split,
            metadata=data.metadata,
            data_shape=tuple(data.x.shape),
        )
    return data.normalized_copy() if normalize else data
