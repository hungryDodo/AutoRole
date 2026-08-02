from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from autorole.data.fire_schema import (
    FireDatasetSpec,
    SENSOR_CHANNEL_ALLOWLIST,
    choose_source_file,
    detect_label,
    detect_node_column,
    detect_time_column,
    discover_csv_files,
    file_sha256,
    filter_progress,
    group_column,
    row_label_values,
    sensor_columns,
)
from autorole.data.fire_splits import (
    binary_group_split,
    scenario_run_split,
    time_group_map,
)
from autorole.data.types import SensorGraphData


def _parse_time_keys(series: pd.Series, floor: str | None) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    if parsed.notna().any():
        if parsed.isna().any():
            raise ValueError("time column mixes parseable and unparseable values")
        if floor is not None:
            parsed = parsed.dt.floor(floor)
        return parsed.astype(str)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(str)
    raise ValueError("time column is neither a timestamp nor a numeric sequence")


def load_fire_series(
    root: Path,
    spec: FireDatasetSpec,
    *,
    max_rows: Optional[int] = None,
    max_steps: Optional[int] = None,
    max_nodes: Optional[int] = None,
    channels: Iterable[str] | None = None,
    exclude_progress: Iterable[str] | None = None,
    preprocessing_profile: str = "continuous_raw",
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    split_protocol: str = "binary_stratified_debug",
    split_fold: int = 0,
    normalization_method: str = "standard_zscore",
    normalization_percentile: float = 99.9,
    normalization_q7_target: float = 0.95,
) -> SensorGraphData:
    path = choose_source_file(discover_csv_files(root), spec.preferred_filename_tokens)
    source_size = path.stat().st_size
    source_hash = file_sha256(path)
    if expected_size_bytes is not None and source_size != int(expected_size_bytes):
        raise ValueError(
            f"source size mismatch for {path}: {source_size} != {expected_size_bytes}"
        )
    if expected_sha256 is not None and source_hash != expected_sha256:
        raise ValueError(
            f"source SHA-256 mismatch for {path}: {source_hash} != {expected_sha256}"
        )
    df = pd.read_csv(path, nrows=max_rows)
    if df.empty:
        raise ValueError(f"fire-series file {path} is empty")
    time_column = detect_time_column(df)
    node_column = detect_node_column(df)
    if node_column is None:
        df["node_id"] = "sensor0"
        node_column = "node_id"
    label_column, label_values, label_semantics = detect_label(df)
    row_labels, label_provenance = row_label_values(df, label_values)
    selected_sensor_columns = sensor_columns(df, channels)
    selected_group_column = group_column(df)
    df = df.copy()
    tensor_label_columns = {
        name: f"_label__{name}" for name in row_labels
    }
    for name, values in row_labels.items():
        df[tensor_label_columns[name]] = values
    raw_time_count = int(df[time_column].nunique())
    df["_time_key"] = _parse_time_keys(df[time_column], spec.time_floor)
    excluded_labels = tuple(
        str(value).strip().lower()
        for value in (
            spec.exclude_progress if exclude_progress is None else exclude_progress
        )
    )
    df, excluded_rows = filter_progress(df, excluded_labels)
    if df.empty:
        raise ValueError("progress filtering removed every fire-series row")
    df = df.sort_values("_time_key")
    nodes = sorted(df[node_column].astype(str).unique().tolist())
    if max_nodes:
        nodes = nodes[:max_nodes]
        df = df[df[node_column].astype(str).isin(nodes)]
    aligned_time_count = int(df["_time_key"].nunique())
    dropped_incomplete_times = 0
    if spec.require_complete_node_times:
        node_counts = df.groupby("_time_key")[node_column].nunique()
        complete_times = node_counts[node_counts == len(nodes)].index
        dropped_incomplete_times = int(node_counts.size - complete_times.size)
        df = df[df["_time_key"].isin(complete_times)]
    times = np.asarray(
        df.sort_values("_time_key")["_time_key"]
        .drop_duplicates()
        .astype(str)
        .tolist(),
        dtype=object,
    )
    if max_steps:
        times = times[:max_steps]
        df = df[df["_time_key"].astype(str).isin(set(times.tolist()))]
    nodes = sorted(df[node_column].astype(str).unique().tolist())
    if not len(times) or not nodes:
        raise ValueError("row/node/step limits selected an empty fire-series tensor")
    time_index = {str(value): index for index, value in enumerate(times)}
    node_index = {value: index for index, value in enumerate(nodes)}
    x = np.zeros(
        (len(times), len(nodes), len(selected_sensor_columns)), dtype=np.float32
    )
    mask = np.zeros_like(x, dtype=np.float32)
    label_tensors = {
        name: np.zeros((len(times), len(nodes)), dtype=np.float32)
        for name in row_labels
    }
    df["_time_slot"] = df["_time_key"].astype(str).map(time_index)
    df["_node_slot"] = df[node_column].astype(str).map(node_index)
    df = df.dropna(subset=["_time_slot", "_node_slot"])
    pair_columns = ["_time_slot", "_node_slot"]
    duplicate_pairs = int(df.duplicated(pair_columns).sum())
    if duplicate_pairs:
        aggregate = {name: "mean" for name in selected_sensor_columns}
        aggregate.update({column: "max" for column in tensor_label_columns.values()})
        tensor_rows = df.groupby(pair_columns, as_index=False).agg(aggregate)
    else:
        tensor_rows = df[
            [*pair_columns, *selected_sensor_columns, *tensor_label_columns.values()]
        ]
    time_slots = tensor_rows["_time_slot"].to_numpy(dtype=np.int64)
    node_slots = tensor_rows["_node_slot"].to_numpy(dtype=np.int64)
    values = tensor_rows[selected_sensor_columns].to_numpy(dtype=np.float32)
    observed = np.isfinite(values)
    x[time_slots, node_slots] = np.where(observed, values, 0.0)
    mask[time_slots, node_slots] = observed.astype(np.float32)
    for name, column in tensor_label_columns.items():
        label_tensors[name][time_slots, node_slots] = tensor_rows[column].to_numpy(
            dtype=np.float32
        )

    group_map = time_group_map(df, selected_group_column, spec.group_aliases)
    groups_by_time = [group_map[str(value)] for value in times]
    labels = label_tensors["event"]
    time_positive = labels.max(axis=1) > 0
    scenario_column = next(
        (
            str(column)
            for column in df.columns
            if str(column).lower() == "scenario_label"
        ),
        None,
    )
    row_groups = df["_time_key"].astype(str).map(group_map)
    if scenario_column is None:
        group_scenarios = {group: "Unknown" for group in set(groups_by_time)}
    else:
        scenario_frame = pd.DataFrame(
            {"group": row_groups, "scenario": df[scenario_column].astype(str)}
        )
        group_scenarios = {
            str(group): str(values.mode().iloc[0])
            for group, values in scenario_frame.groupby("group")["scenario"]
        }
    if split_protocol == "scenario_run_fold":
        split, split_groups, split_strategy = scenario_run_split(
            groups_by_time, group_scenarios, time_positive, int(split_fold)
        )
    elif split_protocol == "binary_stratified_debug":
        split, split_groups, split_strategy = binary_group_split(
            groups_by_time, time_positive
        )
    else:
        raise ValueError(f"unsupported fire-series split protocol: {split_protocol}")
    split_label_counts = {
        name: {
            "positive": int(labels[getattr(split, name)].sum()),
            "total": int(labels[getattr(split, name)].size),
        }
        for name in ("train", "val", "test")
    }
    split_scenarios = {
        name: sorted({group_scenarios[group] for group in groups})
        for name, groups in split_groups.items()
    }
    group_positive = {
        group: bool(time_positive[np.asarray(groups_by_time) == group].any())
        for group in set(groups_by_time)
    }
    parsed_times = pd.to_datetime(pd.Series(times), errors="coerce", utc=True)
    group_boundaries = [
        index
        for index in range(1, len(groups_by_time))
        if groups_by_time[index] != groups_by_time[index - 1]
    ]
    sequence_reset_indices = [0, *group_boundaries]
    time_gap_indices: list[int] = []
    if parsed_times.notna().all() and len(parsed_times) > 1:
        differences = parsed_times.diff().dt.total_seconds().to_numpy()
        time_gap_indices = [
            int(index)
            for index in np.flatnonzero(
                differences > 1.5 * spec.expected_period_seconds
            )
        ]
        sequence_reset_indices.extend(time_gap_indices)
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=times,
        node_ids=nodes,
        channel_names=selected_sensor_columns,
        coords=None,
        edge_index=np.zeros((2, 0), dtype=np.int64),
        edge_weight=np.zeros((0,), dtype=np.float32),
        labels=label_tensors,
        metadata={
            "dataset": spec.name,
            "source_file": str(path),
            "source_size_bytes": source_size,
            "source_sha256": source_hash,
            "source_license": spec.license_name,
            "source_doi": spec.doi,
            "source_version": spec.version,
            "source_columns": [str(column) for column in df.columns if not str(column).startswith("_")],
            "time_column": time_column,
            "node_column": node_column,
            "label_column": label_column,
            "label_semantics": label_semantics,
            "label_provenance": label_provenance,
            "group_column": selected_group_column,
            "group_aliases": [list(pair) for pair in spec.group_aliases],
            "split_strategy": split_strategy,
            "split_protocol": split_protocol,
            "split_fold": int(split_fold),
            "split_paper_eligible": False,
            "split_groups": split_groups,
            "split_label_counts": split_label_counts,
            "split_scenarios": split_scenarios,
            "group_scenarios": group_scenarios,
            "group_positive": group_positive,
            # Preserve one run identifier per tensor time step so recurrent replay
            # can prove that windows and hidden state never cross experiments.
            "groups_by_time": groups_by_time,
            "preprocessing_profile": preprocessing_profile,
            "excluded_progress_labels": list(excluded_labels),
            "excluded_progress_rows": excluded_rows,
            "time_alignment_floor": spec.time_floor,
            "raw_unique_times": raw_time_count,
            "aligned_unique_times": aligned_time_count,
            "dropped_incomplete_times": dropped_incomplete_times,
            "duplicate_node_time_rows": duplicate_pairs,
            "expected_period_seconds": spec.expected_period_seconds,
            "sequence_reset_indices": sorted(set(sequence_reset_indices)),
            "sequence_group_boundary_count": len(group_boundaries),
            "time_gap_count": len(time_gap_indices),
            "coordinate_provenance": "absent",
            "graph_provenance": "none_until_official_geometry_is_registered",
            "row_limit": max_rows,
            "step_limit": max_steps,
        },
        split=split,
    )
    data.fit_normalization(
        method=normalization_method,
        percentile=normalization_percentile,
        q7_target=normalization_q7_target,
    )
    return data


__all__ = [
    "FireDatasetSpec",
    "SENSOR_CHANNEL_ALLOWLIST",
    "choose_source_file",
    "discover_csv_files",
    "file_sha256",
    "load_fire_series",
]
