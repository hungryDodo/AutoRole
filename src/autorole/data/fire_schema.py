from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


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
GROUP_COLUMNS = (
    "anomaly_scenario",
    "experiment_number",
    "experiment_id",
    "run_id",
    "trial_id",
)


@dataclass(frozen=True)
class FireDatasetSpec:
    name: str
    preferred_filename_tokens: tuple[str, ...]
    license_name: str = "CC BY 4.0"
    doi: str | None = None
    version: int | None = None
    exclude_progress: tuple[str, ...] = ()
    time_floor: str | None = None
    require_complete_node_times: bool = True
    expected_period_seconds: float = 10.0
    group_aliases: tuple[tuple[str, str], ...] = ()


def discover_csv_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".csv"
        and not path.name.startswith(".")
    )


def choose_source_file(files: list[Path], tokens: Iterable[str]) -> Path:
    if not files:
        raise FileNotFoundError("no fire-series CSV files found")
    lowered_tokens = tuple(token.lower() for token in tokens)
    for token in lowered_tokens:
        matches = [path for path in files if token in path.name.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return max(matches, key=lambda path: path.stat().st_size)
    return max(files, key=lambda path: path.stat().st_size)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_time_column(df: pd.DataFrame) -> str:
    lower = {str(column).lower(): str(column) for column in df.columns}
    for candidate in ("date", "timestamp", "datetime", "time"):
        if candidate in lower:
            return lower[candidate]
    unnamed = next(
        (
            str(column)
            for column in df.columns
            if str(column).lower().startswith("unnamed")
        ),
        None,
    )
    return unnamed or str(df.columns[0])


def detect_node_column(df: pd.DataFrame) -> Optional[str]:
    for column in df.columns:
        if str(column).lower() in {"sensor_id", "node_id", "moteid"}:
            return str(column)
    return None


def binary_values(
    series: pd.Series, positive: set[str], negative: set[str]
) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return (numeric > 0).astype(np.float32).to_numpy()
    values = series.astype(str).str.strip().str.lower()
    unknown = sorted(set(values.unique()) - positive - negative)
    if unknown:
        raise ValueError(f"unrecognized fire-series labels: {unknown}")
    return values.isin(positive).astype(np.float32).to_numpy()


def detect_label(df: pd.DataFrame) -> tuple[str, np.ndarray, str]:
    lower = {str(column).lower(): str(column) for column in df.columns}
    if "fire_label" in lower:
        column = lower["fire_label"]
        values = binary_values(
            df[column],
            {"fire", "1", "true", "yes"},
            {
                "nofire",
                "no_fire",
                "nonfire",
                "background",
                "nuisance",
                "normal",
                "0",
                "false",
                "no",
            },
        )
        return column, values, "fire_vs_nonfire"
    if "fire" in lower:
        column = lower["fire"]
        values = binary_values(
            df[column], {"fire", "1", "true", "yes"}, {"nofire", "0", "false", "no"}
        )
        return column, values, "fire_vs_nonfire"
    if "ternary_label" in lower:
        column = lower["ternary_label"]
        values = binary_values(
            df[column],
            {"fire", "1", "true"},
            {"background", "nuisance", "normal", "0", "false"},
        )
        return column, values, "fire_vs_background_or_nuisance"
    if "anomaly_label" in lower:
        column = lower["anomaly_label"]
        values = binary_values(
            df[column], {"anomaly", "1", "true"}, {"normal", "background", "0", "false"}
        )
        return column, values, "anomaly_vs_normal"
    raise ValueError("fire-series file has no recognized fire/anomaly label column")


def row_label_values(
    df: pd.DataFrame, event_values: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    lower = {str(column).lower(): str(column) for column in df.columns}
    labels = {"event": event_values, "publisher_fire": event_values.copy()}
    provenance = {
        "event": "publisher fire target",
        "publisher_fire": "publisher fire target",
    }
    if "anomaly_label" in lower:
        column = lower["anomaly_label"]
        labels["publisher_anomaly"] = binary_values(
            df[column], {"anomaly", "1", "true"}, {"normal", "background", "0", "false"}
        )
        provenance["publisher_anomaly"] = column
    if "nuisance" in lower:
        column = lower["nuisance"]
        labels["publisher_nuisance"] = binary_values(
            df[column], {"nuisance", "1", "true"}, {"normal", "0", "false"}
        )
        provenance["publisher_nuisance"] = column
    scenario_column = lower.get("scenario_label")
    if scenario_column is not None:
        scenario = df[scenario_column].astype(str).str.strip().str.lower()
        fire_names = {"wood", "candles", "cable", "lunts"}
        nuisance_names = {
            "abrasive_cutting",
            "co",
            "deodorant",
            "ethanol",
            "exhaust",
            "green_waste",
            "hairspray",
            "smoke",
            "welding",
        }
        labels["semantic_fire"] = scenario.isin(fire_names).to_numpy(dtype=np.float32)
        labels["semantic_nuisance"] = scenario.isin(nuisance_names).to_numpy(
            dtype=np.float32
        )
        provenance["semantic_fire"] = f"scenario whitelist from {scenario_column}"
        provenance["semantic_nuisance"] = f"scenario whitelist from {scenario_column}"
    return labels, provenance


def sensor_columns(
    df: pd.DataFrame, requested: Iterable[str] | None = None
) -> list[str]:
    lower = {str(column).lower(): str(column) for column in df.columns}
    requested_names = (
        tuple(requested) if requested is not None else SENSOR_CHANNEL_ALLOWLIST
    )
    disallowed = sorted(set(requested_names) - set(SENSOR_CHANNEL_ALLOWLIST))
    if disallowed:
        raise ValueError(f"non-sensor or unsupported fire-series channels: {disallowed}")
    columns = [
        lower[name.lower()]
        for name in requested_names
        if name.lower() in lower
    ]
    missing = [name for name in requested_names if name.lower() not in lower]
    if requested is not None and missing:
        raise ValueError(f"requested fire-series channels are absent: {missing}")
    columns = [column for column in columns if pd.api.types.is_numeric_dtype(df[column])]
    if not columns:
        raise ValueError("fire-series file has no allowlisted numeric sensor channels")
    return columns


def group_column(df: pd.DataFrame) -> str | None:
    lower = {str(column).lower(): str(column) for column in df.columns}
    return next((lower[name] for name in GROUP_COLUMNS if name in lower), None)


def filter_progress(
    df: pd.DataFrame, excluded: tuple[str, ...]
) -> tuple[pd.DataFrame, int]:
    lower = {str(column).lower(): str(column) for column in df.columns}
    progress_column = lower.get("progress_label")
    if progress_column is None or not excluded:
        return df, 0
    values = df[progress_column].astype(str).str.strip().str.lower()
    keep = ~values.isin(set(excluded))
    return df.loc[keep].copy(), int((~keep).sum())


__all__ = [
    "FireDatasetSpec",
    "SENSOR_CHANNEL_ALLOWLIST",
    "choose_source_file",
    "detect_label",
    "detect_node_column",
    "detect_time_column",
    "discover_csv_files",
    "file_sha256",
    "filter_progress",
    "group_column",
    "row_label_values",
    "sensor_columns",
]
