from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData


def lwsndr_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "LWSNDR", "lwsndr")


def discover_lwsndr_files(data_root: str | Path | None = None) -> Dict[str, list[Path]]:
    root = lwsndr_root(data_root)
    files = sorted(root.rglob("*.txt")) if root.exists() else []
    return {
        "multihop": [p for p in files if "multi" in str(p).lower()],
        "singlehop": [p for p in files if "single" in str(p).lower()],
    }


def _read_labelled_file(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().replace("\ufeff", "").split()
            if len(parts) != 5:
                continue
            try:
                reading = int(float(parts[0]))
                mote = int(float(parts[1]))
                humidity = float(parts[2])
                temperature = float(parts[3])
                label = int(float(parts[4]))
            except ValueError:
                continue
            rows.append((reading, mote, humidity, temperature, label))
    df = pd.DataFrame(rows, columns=["time", "node_id", "humidity", "temperature", "label"])
    df["source_file"] = path.name
    return df


def _load_files(files: Iterable[Path]) -> pd.DataFrame:
    frames = [_read_labelled_file(Path(p)) for p in files]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_multihop(data_root: str | Path | None = None) -> pd.DataFrame:
    return _load_files(discover_lwsndr_files(data_root)["multihop"])


def load_singlehop(data_root: str | Path | None = None) -> pd.DataFrame:
    return _load_files(discover_lwsndr_files(data_root)["singlehop"])


def _table_to_sensor_graph(df: pd.DataFrame, subset: str) -> SensorGraphData:
    if df.empty:
        raise FileNotFoundError(f"No parsed LWSNDR rows for subset {subset}")
    times = np.asarray(sorted(df["time"].unique().tolist()), dtype=np.int64)
    nodes = sorted(df["node_id"].unique().tolist())
    ti = {t: i for i, t in enumerate(times)}
    ni = {n: i for i, n in enumerate(nodes)}
    channels = ["humidity", "temperature"]
    x = np.zeros((len(times), len(nodes), len(channels)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=np.float32)
    labels = np.zeros((len(times), len(nodes)), dtype=np.float32)
    for row in df.itertuples(index=False):
        t = ti[int(row.time)]
        n = ni[int(row.node_id)]
        x[t, n, 0] = float(row.humidity)
        x[t, n, 1] = float(row.temperature)
        mask[t, n, :] = 1.0
        labels[t, n] = float(row.label)
    edges = []
    for i in range(len(nodes) - 1):
        edges.extend([(i, i + 1), (i + 1, i)])
    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
    edge_weight = np.ones((edge_index.shape[1],), dtype=np.float32)
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=times,
        node_ids=[str(n) for n in nodes],
        channel_names=channels,
        coords=None,
        edge_index=edge_index,
        edge_weight=edge_weight,
        labels={"event": labels},
        metadata={
            "dataset": "lwsndr",
            "subset": subset,
            "coordinate_provenance": "absent",
            "graph_default": "synthetic_node_id_chain",
            "label_mean": float(labels.mean()),
        },
    )
    data.chronological_split()
    data.fit_normalization()
    return data


def convert_to_event_dataset(data_root: str | Path | None = None, subset: str = "multihop") -> SensorGraphData:
    df = load_multihop(data_root) if subset == "multihop" else load_singlehop(data_root)
    if df.empty and subset == "multihop":
        df = load_singlehop(data_root)
        subset = "singlehop"
    return _table_to_sensor_graph(df, subset)


def load_lwsndr_dataset(data_root: str | Path | None = None, subset: str = "multihop") -> SensorGraphData:
    return convert_to_event_dataset(data_root, subset)


def load_lwsndr(cfg: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an LWSNDR-like table.

    This adapter accepts CSV files with columns similar to:
    `time,node_id,temperature,humidity,label`. The official files may require a
    small conversion step; see docs/datasets.md.
    """
    raw_dir = Path(cfg["data"]["lwsndr"]["raw_dir"])
    candidates = list(raw_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No converted LWSNDR CSV found in {raw_dir}")
    df = pd.read_csv(candidates[0])
    nodes = sorted(df["node_id"].unique().tolist())
    times = sorted(df["time"].unique().tolist())
    ni = {n: k for k, n in enumerate(nodes)}
    ti = {t: k for k, t in enumerate(times)}
    x = np.zeros((len(times), len(nodes), 2), dtype=np.float32)
    mask = np.zeros_like(x)
    labels = np.zeros((len(times), len(nodes)), dtype=np.float32)
    for row in df.itertuples(index=False):
        t = ti[getattr(row, "time")]
        n = ni[getattr(row, "node_id")]
        x[t, n, 0] = float(getattr(row, "temperature"))
        x[t, n, 1] = float(getattr(row, "humidity"))
        mask[t, n] = 1.0
        labels[t, n] = float(getattr(row, "label", 0))
    return x, mask, labels
