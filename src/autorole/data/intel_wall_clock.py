"""Wall-clock aligned Intel Lab adapter for current spatial experiments.

The source ``epoch`` column is a sequence number local to each mote. It is
retained as provenance but is not a safe global join key across the full
deployment because motes restart and join the collection at different times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from autorole.data.intel import (
    CHANNELS,
    _coords_for_nodes,
    build_graph,
    intel_root,
    parse_connectivity,
    parse_coordinates,
    parse_readings,
)
from autorole.data.types import SensorGraphData


DEFAULT_PLAUSIBILITY_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "light": (0.0, 100_000.0),
    "voltage": (2.0, 3.0),
}


def _validate_bin_minutes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("bin_minutes must be a positive integer")
    return value


def _validate_bounds(
    channels: list[str], bounds: Mapping[str, tuple[float, float]]
) -> dict[str, tuple[float, float]]:
    if set(bounds) != set(channels):
        raise ValueError("plausibility bounds must match the selected channels")
    normalized: dict[str, tuple[float, float]] = {}
    for channel in channels:
        raw = bounds[channel]
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise ValueError(f"invalid plausibility bounds for {channel}")
        low, high = float(raw[0]), float(raw[1])
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError(f"invalid plausibility bounds for {channel}")
        normalized[channel] = (low, high)
    return normalized


def build_wall_clock_node_tensor(
    readings: pd.DataFrame,
    *,
    channels: Iterable[str] = CHANNELS,
    bin_minutes: int = 1,
    plausibility_bounds: Mapping[str, tuple[float, float]] | None = None,
    node_ids: Iterable[int] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    max_steps: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], dict[str, object]]:
    """Align readings to a contiguous wall-clock grid and preserve missing cells.

    Bins are half-open ``[t, t + bin)`` intervals. Multiple valid readings from
    the same mote and bin are averaged. The source epoch never participates in
    alignment. ``end`` is exclusive.
    """

    minutes = _validate_bin_minutes(bin_minutes)
    selected_channels = [str(channel) for channel in channels]
    if not selected_channels or any(
        channel not in readings for channel in selected_channels
    ):
        raise ValueError("selected channels must be present in the readings")
    raw_bounds = (
        {
            channel: DEFAULT_PLAUSIBILITY_BOUNDS[channel]
            for channel in selected_channels
        }
        if plausibility_bounds is None
        else plausibility_bounds
    )
    bounds = _validate_bounds(selected_channels, raw_bounds)
    if "timestamp" not in readings:
        raise ValueError("readings must contain parsed source timestamps")
    frame = readings.dropna(subset=["timestamp", "moteid"]).copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"])
    if start is not None:
        frame = frame[frame["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame[frame["timestamp"] < pd.Timestamp(end)]
    if node_ids is not None:
        requested_nodes = sorted({int(node) for node in node_ids})
        frame = frame[frame["moteid"].isin(requested_nodes)]
    else:
        requested_nodes = sorted(int(node) for node in frame["moteid"].unique())
    if frame.empty or not requested_nodes:
        raise ValueError("wall-clock selection contains no Intel readings")

    invalid_counts: dict[str, int] = {}
    valid_counts: dict[str, int] = {}
    for channel in selected_channels:
        numeric = pd.to_numeric(frame[channel], errors="coerce")
        low, high = bounds[channel]
        valid = numeric.notna() & np.isfinite(numeric) & numeric.between(low, high)
        invalid_counts[channel] = int((numeric.notna() & ~valid).sum())
        valid_counts[channel] = int(valid.sum())
        frame[channel] = numeric.where(valid)

    frequency = f"{minutes}min"
    frame["time_bin"] = frame["timestamp"].dt.floor(frequency)
    grouped = frame.groupby(["time_bin", "moteid"], as_index=False)[
        selected_channels
    ].mean(numeric_only=True)
    bins = pd.date_range(grouped["time_bin"].min(), grouped["time_bin"].max(), freq=frequency)
    if max_steps is not None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        bins = bins[:max_steps]
        grouped = grouped[grouped["time_bin"].isin(bins)]
    node_names = [str(node) for node in requested_nodes]
    node_index = {node: index for index, node in enumerate(requested_nodes)}
    time_index = {value: index for index, value in enumerate(bins)}
    values = np.zeros(
        (len(bins), len(requested_nodes), len(selected_channels)), dtype=np.float32
    )
    mask = np.zeros_like(values)
    duplicate_rows = int(
        len(frame) - frame.groupby(["time_bin", "moteid"], dropna=False).ngroups
    )
    for row in grouped.itertuples(index=False):
        if row.time_bin not in time_index:
            continue
        time_offset = time_index[row.time_bin]
        node_offset = node_index[int(row.moteid)]
        for channel_offset, channel in enumerate(selected_channels):
            value = getattr(row, channel)
            if pd.notna(value):
                values[time_offset, node_offset, channel_offset] = float(value)
                mask[time_offset, node_offset, channel_offset] = 1.0
    observed_per_step = np.sum(mask, axis=(1, 2))
    metadata: dict[str, object] = {
        "alignment": "source_wall_clock_contiguous_half_open_bins",
        "bin_minutes": minutes,
        "epoch_used_for_alignment": False,
        "source_epoch_semantics": "per_mote_sequence_number_not_global_join_key",
        "plausibility_bounds": {
            channel: list(bounds[channel]) for channel in selected_channels
        },
        "invalid_value_counts": invalid_counts,
        "valid_value_counts": valid_counts,
        "rows_collapsed_within_node_bins": duplicate_rows,
        "all_missing_time_bins": int(np.sum(observed_per_step == 0)),
        "gap_reset_required": True,
    }
    return (
        values,
        mask,
        bins.to_numpy(dtype="datetime64[ns]"),
        node_names,
        selected_channels,
        metadata,
    )


def load_intel_wall_clock_dataset(
    data_root: str | Path | None = None,
    *,
    channels: Iterable[str] = CHANNELS,
    bin_minutes: int = 1,
    plausibility_bounds: Mapping[str, tuple[float, float]] | None = None,
    node_ids: Iterable[int] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    max_rows: Optional[int] = None,
    max_steps: Optional[int] = None,
    graph_cfg: Optional[dict[str, object]] = None,
) -> SensorGraphData:
    """Load the current, wall-clock-correct Intel spatial representation."""

    root = intel_root(data_root)
    readings = parse_readings(root / "data.txt", max_rows=max_rows)
    coords_frame = parse_coordinates(root / "mote_locs.txt")
    coordinate_ids = set(int(value) for value in coords_frame["moteid"].tolist())
    undocumented = sorted(
        set(int(value) for value in readings["moteid"].unique()) - coordinate_ids
    )
    readings = readings[readings["moteid"].isin(coordinate_ids)].copy()
    requested_nodes = node_ids
    if requested_nodes is None:
        requested_nodes = sorted(int(value) for value in readings["moteid"].unique())
    values, mask, timestamps, names, selected_channels, clock_metadata = (
        build_wall_clock_node_tensor(
            readings,
            channels=channels,
            bin_minutes=bin_minutes,
            plausibility_bounds=plausibility_bounds,
            node_ids=requested_nodes,
            start=start,
            end=end,
            max_steps=max_steps,
        )
    )
    coords = _coords_for_nodes(coords_frame, names)
    connectivity_path = root / "connectivity.txt"
    connectivity = parse_connectivity(connectivity_path) if connectivity_path.exists() else None
    graph = dict(graph_cfg or {})
    mode = str(graph.get("mode", "coord_knn"))
    edge_index, edge_weight = build_graph(
        names,
        coords=coords,
        connectivity=connectivity,
        mode=mode,
        k=int(graph.get("k", graph.get("max_degree", 4))),
        radius=float(graph.get("radius", graph.get("radius_m", 5.0))),
        threshold=float(graph.get("connectivity_threshold", 0.5)),
        max_degree=int(graph.get("max_degree", graph.get("k", 4))),
        directed=bool(graph.get("directed", True)),
        self_loops=bool(graph.get("self_loops", False)),
    )
    if mode.startswith("connectivity") and edge_index.shape[1] == 0:
        raise ValueError("requested Intel connectivity graph produced no edges")
    data = SensorGraphData(
        x=values,
        mask=mask,
        timestamps=timestamps,
        node_ids=names,
        channel_names=selected_channels,
        coords=coords,
        edge_index=edge_index,
        edge_weight=edge_weight,
        metadata={
            "dataset": "intel_lab_wall_clock",
            "source_root": str(root),
            "clock": clock_metadata,
            "dropped_mote_ids_without_coordinates": undocumented,
            "graph_mode": mode,
            "coordinate_provenance": str(root / "mote_locs.txt"),
            "radio_provenance": (
                str(connectivity_path)
                if mode.startswith("connectivity")
                else "none_coordinate_edges_are_not_radio_measurements"
            ),
            "topology_claim": (
                "published_average_directed_radio_connectivity"
                if mode.startswith("connectivity")
                else "registered_metric_geometry_with_derived_policy_edges_not_radio_trace"
            ),
        },
    )
    data.chronological_split()
    data.fit_normalization()
    return data
