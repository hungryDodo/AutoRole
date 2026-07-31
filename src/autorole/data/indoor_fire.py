from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData, SplitInfo


SENSOR_CHANNEL_ALLOWLIST = (
    "CO2_Room",
    "CO_Room",
    "H2_Room",
    "Humidity_Room",
    "PM05_Room",
    "PM100_Room",
    "PM10_Room",
    "PM25_Room",
    "PM40_Room",
    "PM_Room_Typical_Size",
    "PM_Total_Room",
    "Temperature_Room",
    "UV_Room",
    "VOC_Room",
    "VOC_Room_RAW",
)
GROUP_COLUMNS = ("experiment_number", "experiment_id", "run_id", "trial_id")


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
    lower = {str(column).lower(): str(column) for column in df.columns}
    for candidate in ("date", "timestamp", "time"):
        if candidate in lower:
            return lower[candidate]
    return str(df.columns[0])


def _detect_node_column(df: pd.DataFrame) -> Optional[str]:
    for column in df.columns:
        lower = str(column).lower()
        if lower in {"sensor_id", "node_id", "moteid"}:
            return str(column)
    return None


def _binary_values(series: pd.Series, positive: set[str], negative: set[str]) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return (numeric > 0).astype(np.float32).to_numpy()
    values = series.astype(str).str.strip().str.lower()
    unknown = sorted(set(values.unique()) - positive - negative)
    if unknown:
        raise ValueError(f"unrecognized Indoor Fire labels: {unknown}")
    return values.isin(positive).astype(np.float32).to_numpy()


def _detect_label(df: pd.DataFrame) -> tuple[str, np.ndarray, str]:
    lower = {str(column).lower(): str(column) for column in df.columns}
    if "fire_label" in lower:
        column = lower["fire_label"]
        values = _binary_values(
            df[column],
            {"fire", "1", "true", "yes"},
            {"nofire", "no_fire", "nonfire", "background", "nuisance", "normal", "0", "false", "no"},
        )
        return column, values, "fire_vs_nonfire"
    if "ternary_label" in lower:
        column = lower["ternary_label"]
        values = _binary_values(
            df[column], {"fire", "1", "true"}, {"background", "nuisance", "normal", "0", "false"}
        )
        return column, values, "fire_vs_background_or_nuisance"
    if "anomaly_label" in lower:
        column = lower["anomaly_label"]
        values = _binary_values(
            df[column], {"anomaly", "1", "true"}, {"normal", "background", "0", "false"}
        )
        return column, values, "anomaly_vs_normal"
    raise ValueError("Indoor Fire file has no recognized fire/anomaly label column")


def _sensor_columns(df: pd.DataFrame) -> list[str]:
    lower = {str(column).lower(): str(column) for column in df.columns}
    columns = [lower[name.lower()] for name in SENSOR_CHANNEL_ALLOWLIST if name.lower() in lower]
    columns = [column for column in columns if pd.api.types.is_numeric_dtype(df[column])]
    if not columns:
        raise ValueError("Indoor Fire file has no allowlisted numeric sensor channels")
    return columns


def _group_column(df: pd.DataFrame) -> str | None:
    lower = {str(column).lower(): str(column) for column in df.columns}
    return next((lower[name] for name in GROUP_COLUMNS if name in lower), None)


def _time_groups(df: pd.DataFrame, group_column: str | None) -> tuple[dict[str, str], list[str]]:
    ordered = df.sort_values("_time").drop_duplicates("_time")
    if group_column is not None:
        base = ordered[group_column].astype("string").fillna("background").astype(str)
    else:
        label_column = next(
            (column for column in ("scenario_label", "progress_label") if column in df.columns),
            None,
        )
        base = (
            ordered[label_column].astype("string").fillna("background").astype(str)
            if label_column is not None
            else pd.Series("unsegmented", index=ordered.index)
        )
    segment = base.ne(base.shift()).cumsum().astype(str)
    groups = (base + ":segment_" + segment).tolist()
    mapping = dict(zip(ordered["_time"].astype(str), groups))
    return mapping, list(dict.fromkeys(groups))


def _group_split(time_groups: list[str]) -> tuple[SplitInfo, dict[str, list[str]]]:
    groups = list(dict.fromkeys(time_groups))
    if len(groups) < 3:
        raise ValueError("grouped Indoor Fire split requires at least three complete groups")
    train_end = min(max(1, int(len(groups) * 0.7)), len(groups) - 2)
    val_end = min(max(train_end + 1, int(len(groups) * 0.85)), len(groups) - 1)
    group_sets = {
        "train": groups[:train_end],
        "val": groups[train_end:val_end],
        "test": groups[val_end:],
    }
    arrays = {
        name: np.asarray([i for i, group in enumerate(time_groups) if group in selected], dtype=np.int64)
        for name, selected in group_sets.items()
    }
    return SplitInfo(**arrays), group_sets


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
    time_column = _detect_time_column(df)
    node_column = _detect_node_column(df)
    if node_column is None:
        df["node_id"] = "sensor0"
        node_column = "node_id"
    label_column, label_values, label_semantics = _detect_label(df)
    sensor_columns = _sensor_columns(df)
    group_column = _group_column(df)
    df = df.copy()
    df["_label"] = label_values
    df["_time"] = pd.to_datetime(df[time_column], errors="coerce")
    if df["_time"].isna().all():
        df["_time"] = np.arange(len(df))
    df = df.sort_values("_time")
    nodes = sorted(df[node_column].astype(str).unique().tolist())
    if max_nodes:
        nodes = nodes[:max_nodes]
        df = df[df[node_column].astype(str).isin(nodes)]
    times = np.asarray(sorted(df["_time"].astype(str).unique().tolist()), dtype=object)
    if max_steps:
        times = times[:max_steps]
        df = df[df["_time"].astype(str).isin(set(times.tolist()))]
    nodes = sorted(df[node_column].astype(str).unique().tolist())
    time_index = {str(value): index for index, value in enumerate(times)}
    node_index = {value: index for index, value in enumerate(nodes)}
    x = np.zeros((len(times), len(nodes), len(sensor_columns)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=np.float32)
    labels = np.zeros((len(times), len(nodes)), dtype=np.float32)
    grouped = df.groupby([df["_time"].astype(str), df[node_column].astype(str)], as_index=False)
    for _, group in grouped:
        time_key = str(group["_time"].astype(str).iloc[0])
        node_key = str(group[node_column].astype(str).iloc[0])
        if time_key not in time_index or node_key not in node_index:
            continue
        t, n = time_index[time_key], node_index[node_key]
        values = group[sensor_columns].mean(numeric_only=True)
        for channel, name in enumerate(sensor_columns):
            if pd.notna(values[name]):
                x[t, n, channel] = float(values[name])
                mask[t, n, channel] = 1.0
        labels[t, n] = float(group["_label"].max())

    group_map, _ = _time_groups(df, group_column)
    groups_by_time = [group_map[str(value)] for value in times]
    split, split_groups = _group_split(groups_by_time)
    edge_index = np.zeros((2, 0), dtype=np.int64)
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=times,
        node_ids=nodes,
        channel_names=sensor_columns,
        coords=None,
        edge_index=edge_index,
        edge_weight=np.zeros((0,), dtype=np.float32),
        labels={"event": labels},
        metadata={
            "dataset": "indoor_fire",
            "source_file": str(path),
            "time_column": time_column,
            "node_column": node_column,
            "label_column": label_column,
            "label_semantics": label_semantics,
            "group_column": group_column,
            "split_strategy": "contiguous_grouped",
            "split_groups": split_groups,
            "coordinate_provenance": "absent",
            "graph_provenance": "none_until_official_geometry_is_registered",
            "row_limit": max_rows,
            "step_limit": max_steps,
        },
        split=split,
    )
    data.fit_normalization()
    return data
