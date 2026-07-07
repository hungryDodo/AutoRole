from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData


def indoor_fire_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "indoor_fire", "Indoor_Fire")


def discover_indoor_fire_files(data_root: str | Path | None = None) -> list[Path]:
    root = indoor_fire_root(data_root)
    if not root.exists():
        return []
    return sorted(list(root.glob("*.csv")) + list(root.glob("*.CSV")))


def _choose_file(files: list[Path]) -> Path:
    if not files:
        raise FileNotFoundError("No Indoor Fire CSV files found")
    for path in files:
        if "detection" in path.name.lower():
            return path
    return files[0]


def _detect_time_column(df: pd.DataFrame) -> str:
    if "Date" in df.columns:
        return "Date"
    first = str(df.columns[0])
    return first


def _detect_node_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if col.lower() in {"sensor_id", "node_id", "moteid"} or "sensor" in col.lower():
            return col
    return None


def _detect_label(df: pd.DataFrame) -> tuple[str, np.ndarray]:
    lower = {c.lower(): c for c in df.columns}
    if "fire_label" in lower:
        col = lower["fire_label"]
        return col, (df[col].astype(str).str.lower() != "nofire").astype(np.float32).to_numpy()
    if "anomaly_label" in lower:
        col = lower["anomaly_label"]
        return col, (df[col].astype(str).str.lower() != "normal").astype(np.float32).to_numpy()
    if "ternary_label" in lower:
        col = lower["ternary_label"]
        return col, (df[col].astype(str).str.lower() != "background").astype(np.float32).to_numpy()
    raise ValueError("Indoor Fire file has no recognized fire/anomaly label column")


def load_indoor_fire_dataset(
    data_root: str | Path | None = None,
    max_rows: Optional[int] = None,
    max_steps: Optional[int] = None,
    max_nodes: Optional[int] = None,
) -> SensorGraphData:
    path = _choose_file(discover_indoor_fire_files(data_root))
    df = pd.read_csv(path, nrows=max_rows)
    if df.empty:
        raise ValueError(f"Indoor Fire file {path} is empty")
    time_col = _detect_time_column(df)
    node_col = _detect_node_column(df)
    if node_col is None:
        df["node_id"] = "sensor0"
        node_col = "node_id"
    label_col, label_values = _detect_label(df)
    numeric_cols = [
        c for c in df.columns
        if c not in {time_col, node_col, label_col}
        and pd.api.types.is_numeric_dtype(df[c])
        and not c.lower().endswith("label")
    ]
    if not numeric_cols:
        raise ValueError(f"Indoor Fire file {path} has no numeric sensor channels")
    df = df.copy()
    df["_label"] = label_values
    df["_time"] = pd.to_datetime(df[time_col], errors="coerce")
    if df["_time"].isna().all():
        df["_time"] = np.arange(len(df))
    df = df.sort_values("_time")
    nodes = sorted(df[node_col].astype(str).unique().tolist())
    if max_nodes:
        nodes = nodes[:max_nodes]
        df = df[df[node_col].astype(str).isin(nodes)]
    times = np.asarray(sorted(df["_time"].astype(str).unique().tolist()), dtype=object)
    if max_steps:
        times = times[:max_steps]
        df = df[df["_time"].astype(str).isin(set(times.tolist()))]
    nodes = sorted(df[node_col].astype(str).unique().tolist())
    ti = {str(t): i for i, t in enumerate(times)}
    ni = {n: i for i, n in enumerate(nodes)}
    x = np.zeros((len(times), len(nodes), len(numeric_cols)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=np.float32)
    labels = np.zeros((len(times), len(nodes)), dtype=np.float32)
    grouped = df.groupby([df["_time"].astype(str), df[node_col].astype(str)], as_index=False)
    for _, group in grouped:
        key_time = str(group["_time"].astype(str).iloc[0])
        key_node = str(group[node_col].astype(str).iloc[0])
        if key_time not in ti or key_node not in ni:
            continue
        t, n = ti[key_time], ni[key_node]
        vals = group[numeric_cols].mean(numeric_only=True)
        for c, name in enumerate(numeric_cols):
            if pd.notna(vals[name]):
                x[t, n, c] = float(vals[name])
                mask[t, n, c] = 1.0
        labels[t, n] = float(group["_label"].max())
    coords = np.stack([np.arange(len(nodes), dtype=np.float32), np.zeros(len(nodes), dtype=np.float32)], axis=1)
    edge_index = np.zeros((2, 0), dtype=np.int64)
    if len(nodes) > 1:
        edges = [(i, j) for i in range(len(nodes)) for j in range(len(nodes)) if i != j]
        edge_index = np.asarray(edges, dtype=np.int64).T
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=times,
        node_ids=nodes,
        channel_names=numeric_cols,
        coords=coords,
        edge_index=edge_index,
        edge_weight=np.ones((edge_index.shape[1],), dtype=np.float32),
        labels={"event": labels},
        metadata={
            "dataset": "indoor_fire",
            "source_file": str(path),
            "time_column": time_col,
            "node_column": node_col,
            "label_column": label_col,
        },
    )
    data.chronological_split()
    data.fit_normalization()
    return data
