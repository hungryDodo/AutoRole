from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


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
