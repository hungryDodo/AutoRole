from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from autorole.data.fire_series import FireDatasetSpec, discover_csv_files, load_fire_series
from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData


INDUSTRIAL_FIRE_SPEC = FireDatasetSpec(
    name="industrial_fire",
    preferred_filename_tokens=("industrial", "fire_detection_multisensornodes", "detection"),
    doi="10.17632/yghykzm4km.1",
    version=1,
    time_floor="10s",
    group_aliases=(("13.0", "14.0"),),
)


def industrial_fire_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(
        data_root,
        "indoor_fire_industrial",
        "industrial_fire",
        "Indoor_Fire_Industrial",
    )


def discover_industrial_fire_files(data_root: str | Path | None = None) -> list[Path]:
    return discover_csv_files(industrial_fire_root(data_root))


def load_industrial_fire_dataset(
    data_root: str | Path | None = None,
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
    return load_fire_series(
        industrial_fire_root(data_root),
        INDUSTRIAL_FIRE_SPEC,
        max_rows=max_rows,
        max_steps=max_steps,
        max_nodes=max_nodes,
        channels=channels,
        exclude_progress=exclude_progress,
        preprocessing_profile=preprocessing_profile,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        split_protocol=split_protocol,
        split_fold=split_fold,
        normalization_method=normalization_method,
        normalization_percentile=normalization_percentile,
        normalization_q7_target=normalization_q7_target,
    )


__all__ = [
    "discover_industrial_fire_files",
    "industrial_fire_root",
    "load_industrial_fire_dataset",
]
