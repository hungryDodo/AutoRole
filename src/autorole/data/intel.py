from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData


READING_COLUMNS = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]
CHANNELS = ["temperature", "humidity", "light", "voltage"]


def intel_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "intel_lab_data", "intel")


def parse_readings(path: str | Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(
        path,
        sep=r"\s+",
        names=READING_COLUMNS,
        engine="python",
        nrows=max_rows,
        na_values=["null", "NaN", "nan"],
    )
    for col in ["epoch", "moteid", *CHANNELS]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    df = df.dropna(subset=["epoch", "moteid"]).copy()
    df["moteid"] = df["moteid"].astype(int)
    return df


def parse_readings_before(path: str | Path, end: str | pd.Timestamp) -> pd.DataFrame:
    """Parse only readings before an exclusive timestamp boundary.

    Intel's file starts with an out-of-order late row, so the scanner cannot stop
    at the first timestamp beyond ``end``.  It reads timestamp tokens throughout
    the file but does not retain or numeric-decode later measurement payloads.
    """

    boundary = pd.Timestamp(end)
    if pd.isna(boundary):
        raise ValueError("Intel bounded-reading end timestamp is invalid")
    boundary_date = boundary.strftime("%Y-%m-%d")
    boundary_time = boundary.strftime("%H:%M:%S.%f").rstrip("0").rstrip(".")
    rows: list[list[str | None]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 2:
                continue
            before = fields[0] < boundary_date or (
                fields[0] == boundary_date and fields[1] < boundary_time
            )
            if before:
                rows.append((fields + [None] * len(READING_COLUMNS))[:len(READING_COLUMNS)])
    frame = pd.DataFrame(rows, columns=READING_COLUMNS)
    for column in ["epoch", "moteid", *CHANNELS]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["timestamp"] = pd.to_datetime(
        frame["date"] + " " + frame["time"], format="mixed", errors="coerce"
    )
    frame = frame.dropna(subset=["timestamp", "epoch", "moteid"]).copy()
    frame["moteid"] = frame["moteid"].astype(int)
    if len(frame) and not bool((frame["timestamp"] < boundary).all()):
        raise AssertionError("Intel bounded-reading parser crossed its timestamp cut")
    return frame


def parse_coordinates(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", names=["moteid", "x", "y"], engine="python")
    df["moteid"] = pd.to_numeric(df["moteid"], errors="coerce").astype("Int64")
    return df.dropna(subset=["moteid", "x", "y"]).astype({"moteid": int})


def parse_connectivity(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", names=["src", "dst", "prob"], engine="python")
    for col in ["src", "dst", "prob"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["src", "dst", "prob"]).astype({"src": int, "dst": int})


def _limit_nodes(df: pd.DataFrame, max_nodes: Optional[int]) -> pd.DataFrame:
    if not max_nodes:
        return df
    counts = df["moteid"].value_counts().head(max_nodes)
    return df[df["moteid"].isin(counts.index)].copy()


def build_time_node_tensor(
    readings: pd.DataFrame,
    channels: Iterable[str] = CHANNELS,
    max_steps: Optional[int] = None,
    max_nodes: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    channels = [c for c in channels if c in readings.columns]
    readings = _limit_nodes(readings, max_nodes)
    grouped = readings.groupby(["epoch", "moteid"], as_index=False)[channels].mean(numeric_only=True)
    epochs = np.asarray(sorted(grouped["epoch"].unique().tolist()), dtype=np.int64)
    if max_steps:
        epochs = epochs[:max_steps]
        grouped = grouped[grouped["epoch"].isin(epochs)]
    node_ids = sorted(grouped["moteid"].unique().tolist())
    node_index = {m: i for i, m in enumerate(node_ids)}
    time_index = {e: i for i, e in enumerate(epochs)}
    x = np.zeros((len(epochs), len(node_ids), len(channels)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=np.float32)
    for row in grouped.itertuples(index=False):
        t = time_index[int(row.epoch)]
        n = node_index[int(row.moteid)]
        for c, name in enumerate(channels):
            val = getattr(row, name)
            if pd.notna(val):
                x[t, n, c] = float(val)
                mask[t, n, c] = 1.0
    return x, mask, epochs, [str(n) for n in node_ids], channels


def _coords_for_nodes(coords: pd.DataFrame, node_ids: list[str]) -> np.ndarray:
    mapping = {str(int(r.moteid)): (float(r.x), float(r.y)) for r in coords.itertuples(index=False)}
    missing = [node for node in node_ids if str(node) not in mapping]
    if missing:
        raise ValueError(f"missing official coordinates for mote IDs: {missing}")
    return np.asarray([mapping[str(node)] for node in node_ids], dtype=np.float32)


def _edge_arrays(edges: list[tuple[int, int, float]]) -> tuple[np.ndarray, np.ndarray]:
    if not edges:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32)
    edge_index = np.asarray([[s, d] for s, d, _ in edges], dtype=np.int64).T
    edge_weight = np.asarray([w for _, _, w in edges], dtype=np.float32)
    return edge_index, edge_weight


def build_graph(
    node_ids: list[str],
    coords: Optional[np.ndarray] = None,
    connectivity: Optional[pd.DataFrame] = None,
    mode: str = "coord_knn",
    k: int = 4,
    radius: float = 5.0,
    threshold: float = 0.5,
    max_degree: Optional[int] = None,
    directed: bool = True,
    self_loops: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    max_degree = int(max_degree or k)
    id_to_idx = {int(n): i for i, n in enumerate(node_ids)}
    edges: list[tuple[int, int, float]] = []
    if mode.startswith("connectivity") or mode == "hybrid":
        if connectivity is not None:
            conn = connectivity[connectivity["src"].isin(id_to_idx) & connectivity["dst"].isin(id_to_idx)].copy()
            if not self_loops:
                conn = conn[conn["src"] != conn["dst"]]
            for _, group in conn.groupby("dst"):
                if mode == "connectivity_threshold":
                    sub = group[group["prob"] >= threshold].sort_values("prob", ascending=False).head(max_degree)
                else:
                    sub = group.sort_values("prob", ascending=False).head(max_degree)
                for row in sub.itertuples(index=False):
                    edges.append((id_to_idx[int(row.src)], id_to_idx[int(row.dst)], float(row.prob)))
    if (mode.startswith("coord") or mode == "hybrid") and coords is not None:
        d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        for i in range(len(node_ids)):
            if mode == "coord_radius":
                ids = [j for j in np.argsort(d[i]).tolist() if (self_loops or j != i) and d[i, j] <= radius]
            else:
                ids = [j for j in np.argsort(d[i]).tolist() if self_loops or j != i]
            for j in ids[:max_degree]:
                weight = 1.0 / (float(d[i, j]) + 1e-6)
                # edge_index is source -> destination. Node i is the receiver
                # selecting its nearest source j, so its mailbox indegree is bounded.
                edges.append((j, i, weight))
    # Dedupe by keeping largest weight.
    best: Dict[tuple[int, int], float] = {}
    for s, d, w in edges:
        if not self_loops and s == d:
            continue
        best[(s, d)] = max(best.get((s, d), -np.inf), float(w))
    if not directed:
        pairs: Dict[tuple[int, int], float] = {}
        for (source, destination), weight in best.items():
            pair = tuple(sorted((source, destination)))
            pairs[pair] = max(pairs.get(pair, -np.inf), weight)
        degree = np.zeros(len(node_ids), dtype=np.int32)
        symmetric = []
        for (left, right), weight in sorted(
            pairs.items(), key=lambda row: (-row[1], row[0])
        ):
            if degree[left] >= max_degree or degree[right] >= max_degree:
                continue
            symmetric.extend(((left, right, weight), (right, left, weight)))
            degree[left] += 1
            degree[right] += 1
        return _edge_arrays(sorted(symmetric))
    bounded = []
    for destination in range(len(node_ids)):
        incoming = [
            (source, destination, weight)
            for (source, target), weight in best.items()
            if target == destination
        ]
        incoming.sort(key=lambda row: (-row[2], row[0]))
        bounded.extend(incoming[:max_degree])
    return _edge_arrays(sorted(bounded))


def load_intel_dataset(
    data_root: str | Path | None = None,
    max_rows: Optional[int] = None,
    max_steps: Optional[int] = None,
    max_nodes: Optional[int] = None,
    graph_cfg: Optional[Dict] = None,
) -> SensorGraphData:
    root = intel_root(data_root)
    readings = parse_readings(root / "data.txt", max_rows=max_rows)
    coords_df = parse_coordinates(root / "mote_locs.txt") if (root / "mote_locs.txt").exists() else None
    conn_df = parse_connectivity(root / "connectivity.txt") if (root / "connectivity.txt").exists() else None
    dropped_mote_ids: list[int] = []
    dropped_rows = 0
    if coords_df is not None:
        coordinate_ids = set(int(value) for value in coords_df["moteid"].tolist())
        reading_ids = set(int(value) for value in readings["moteid"].unique().tolist())
        dropped_mote_ids = sorted(reading_ids - coordinate_ids)
        if dropped_mote_ids:
            keep = readings["moteid"].isin(coordinate_ids)
            dropped_rows = int((~keep).sum())
            readings = readings[keep].copy()
    x, mask, epochs, node_ids, channels = build_time_node_tensor(readings, CHANNELS, max_steps, max_nodes)
    coords = _coords_for_nodes(coords_df, node_ids) if coords_df is not None else None
    graph_cfg = graph_cfg or {}
    edge_index, edge_weight = build_graph(
        node_ids,
        coords=coords,
        connectivity=conn_df,
        mode=graph_cfg.get("mode", "coord_knn"),
        k=int(graph_cfg.get("k", graph_cfg.get("max_degree", 4))),
        radius=float(graph_cfg.get("radius", graph_cfg.get("radius_m", 5.0))),
        threshold=float(graph_cfg.get("connectivity_threshold", 0.5)),
        max_degree=int(graph_cfg.get("max_degree", graph_cfg.get("k", 4))),
        directed=bool(graph_cfg.get("directed", True)),
        self_loops=bool(graph_cfg.get("self_loops", False)),
    )
    graph_mode = str(graph_cfg.get("mode", "coord_knn"))
    if graph_mode.startswith("connectivity") and edge_index.shape[1] == 0:
        raise ValueError(
            "requested Intel connectivity graph produced no edges; refusing coordinate fallback"
        )
    if graph_mode.startswith("connectivity"):
        graph_provenance = f"registered_radio_connectivity:{root / 'connectivity.txt'}"
        topology_claim = "dataset_average_directed_radio_connectivity_policy_graph"
        topology_evidence_class = "published_average_radio_connectivity"
    elif graph_mode == "hybrid":
        graph_provenance = (
            f"registered_hybrid_coordinates_connectivity:{root / 'mote_locs.txt'}:"
            f"{root / 'connectivity.txt'}"
        )
        topology_claim = (
            "registered_coordinates_plus_average_radio_connectivity_policy_graph"
        )
        topology_evidence_class = "published_connectivity_plus_registered_geometry"
    else:
        graph_provenance = f"registered_coordinate_derived:{root / 'mote_locs.txt'}"
        topology_claim = (
            "registered_node_coordinates_with_derived_policy_edges_not_radio_link_trace"
        )
        topology_evidence_class = "registered_geometry_derived_policy"
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=epochs,
        node_ids=node_ids,
        channel_names=channels,
        coords=coords,
        edge_index=edge_index,
        edge_weight=edge_weight,
        metadata={
            "dataset": "intel",
            "source_root": str(root),
            "raw_rows_read": int(len(readings)),
            "graph_mode": graph_mode,
            "graph_provenance": graph_provenance,
            "topology_claim": topology_claim,
            "topology_evidence_class": topology_evidence_class,
            "has_connectivity": conn_df is not None,
            "has_coords": coords is not None,
            "coordinate_provenance": str(root / "mote_locs.txt") if coords is not None else "absent",
            "dropped_mote_ids_without_coordinates": dropped_mote_ids,
            "dropped_rows_without_coordinates": dropped_rows,
        },
    )
    data.chronological_split()
    data.fit_normalization()
    return data
