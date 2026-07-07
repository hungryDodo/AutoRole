from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = ["date", "time", "epoch", "moteid", "temperature", "humidity", "light", "voltage"]


def load_raw_table(raw_dir: str | Path) -> pd.DataFrame:
    """Load Intel Berkeley Lab data if the text file has been downloaded.

    Expected raw file names vary across mirrors. This adapter searches for a
    `.txt`, `.csv`, or `.gz` file and normalizes the common columns. The project
    intentionally does not redistribute the dataset.
    """
    raw_dir = Path(raw_dir)
    candidates = list(raw_dir.glob("*.txt")) + list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.gz"))
    if not candidates:
        raise FileNotFoundError(
            f"No Intel Lab data file found in {raw_dir}. See docs/datasets.md for download instructions."
        )
    path = candidates[0]
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, sep=r"\s+", names=EXPECTED_COLUMNS, engine="python")
    return df


def table_to_tensor(df: pd.DataFrame, channels=("temperature", "humidity", "light")) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert long table to [T, N, C] tensor with mask.

    The timestamp alignment here is conservative: each epoch becomes one time
    index, and missing mote readings are masked out.
    """
    motes = sorted(df["moteid"].dropna().astype(int).unique().tolist())
    epochs = sorted(df["epoch"].dropna().astype(int).unique().tolist())
    mote_index = {m: i for i, m in enumerate(motes)}
    epoch_index = {e: i for i, e in enumerate(epochs)}
    x = np.zeros((len(epochs), len(motes), len(channels)), dtype=np.float32)
    mask = np.zeros_like(x, dtype=np.float32)
    for row in df.itertuples(index=False):
        if pd.isna(getattr(row, "moteid")) or pd.isna(getattr(row, "epoch")):
            continue
        t = epoch_index[int(getattr(row, "epoch"))]
        n = mote_index[int(getattr(row, "moteid"))]
        for c, name in enumerate(channels):
            val = getattr(row, name)
            if not pd.isna(val):
                x[t, n, c] = float(val)
                mask[t, n, c] = 1.0
    positions = np.zeros((len(motes), 2), dtype=np.float32)  # Fill with coordinates if `mote_locs.txt` is provided.
    return x, mask, positions


def load_intel_lab(cfg: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = load_raw_table(cfg["data"]["intel_lab"]["raw_dir"])
    return table_to_tensor(df, tuple(cfg["data"].get("channels", ["temperature", "humidity", "light"])))
