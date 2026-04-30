from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class DatasetConfig:
    dataset_id: str
    version: str
    modalities: List[str]
    sample_rate_hz: float
    label_map: Dict[int, str]
    default_window_sec: float
    default_stride_sec: float
    split_policy: str
    download_mode: str
    source_url: str
    license_note: str
    priority: int

    @property
    def num_classes(self) -> int:
        return len(self.label_map)


DATASET_REGISTRY: Dict[str, DatasetConfig] = {
    "uci_har": DatasetConfig(
        dataset_id="uci_har",
        version="1.0",
        modalities=["accel", "gyro"],
        sample_rate_hz=50.0,
        label_map={
            0: "walking",
            1: "walking_upstairs",
            2: "walking_downstairs",
            3: "sitting",
            4: "standing",
            5: "laying",
        },
        default_window_sec=2.56,
        default_stride_sec=1.28,
        split_policy="subject_disjoint",
        download_mode="manual",
        source_url="https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
        license_note="Dataset license applies; citation required.",
        priority=1,
    ),
    "wisdm": DatasetConfig(
        dataset_id="wisdm",
        version="1.0",
        modalities=["accel"],
        sample_rate_hz=20.0,
        label_map={
            0: "walking",
            1: "jogging",
            2: "upstairs",
            3: "downstairs",
            4: "sitting",
            5: "standing",
        },
        default_window_sec=10.0,
        default_stride_sec=5.0,
        split_policy="subject_disjoint",
        download_mode="manual",
        source_url="https://www.cis.fordham.edu/wisdm/dataset.php",
        license_note="Dataset license applies; check source terms.",
        priority=1,
    ),
    "pamap2": DatasetConfig(
        dataset_id="pamap2",
        version="1.0",
        modalities=["accel", "gyro", "mag"],
        sample_rate_hz=100.0,
        label_map={
            0: "lying",
            1: "sitting",
            2: "standing",
            3: "walking",
            4: "running",
            5: "cycling",
            6: "nordic_walking",
            7: "ascending_stairs",
            8: "descending_stairs",
            9: "vacuum_cleaning",
            10: "ironing",
            11: "rope_jumping",
        },
        default_window_sec=5.12,
        default_stride_sec=2.56,
        split_policy="subject_disjoint",
        download_mode="manual",
        source_url="https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring",
        license_note="Dataset license applies; check source terms.",
        priority=2,
    ),
    "mhealth": DatasetConfig(
        dataset_id="mhealth",
        version="1.0",
        modalities=["accel", "gyro", "mag", "ecg"],
        sample_rate_hz=50.0,
        label_map={
            0: "standing",
            1: "walking",
            2: "stairs_up",
            3: "stairs_down",
            4: "lying",
            5: "sitting",
            6: "rope_jumping",
            7: "cycling",
            8: "jogging",
            9: "running",
            10: "jump_front",
            11: "jump_back",
            12: "standing_sitting_transfer",
        },
        default_window_sec=10.0,
        default_stride_sec=5.0,
        split_policy="subject_disjoint",
        download_mode="manual",
        source_url="https://archive.ics.uci.edu/dataset/342/mhealth+dataset",
        license_note="Dataset license applies; check source terms.",
        priority=2,
    ),
    "opportunity": DatasetConfig(
        dataset_id="opportunity",
        version="1.0",
        modalities=["accel", "gyro", "mag"],
        sample_rate_hz=30.0,
        label_map={0: "null", 1: "locomotion"},
        default_window_sec=3.0,
        default_stride_sec=1.5,
        split_policy="subject_disjoint",
        download_mode="manual",
        source_url="https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition",
        license_note="Dataset license applies; check source terms.",
        priority=3,
    ),
    "synthetic": DatasetConfig(
        dataset_id="synthetic",
        version="1.0",
        modalities=["accel", "gyro"],
        sample_rate_hz=50.0,
        label_map={0: "walk", 1: "sit", 2: "stand"},
        default_window_sec=2.56,
        default_stride_sec=1.28,
        split_policy="subject_disjoint",
        download_mode="dry_run",
        source_url="",
        license_note="Generated in-process for smoke testing.",
        priority=0,
    ),
}


def get_dataset_config(dataset_id: str) -> DatasetConfig:
    if dataset_id not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY.keys()))
        raise ValueError(f"Unknown dataset '{dataset_id}'. Available: {available}")
    return DATASET_REGISTRY[dataset_id]


def list_datasets() -> List[str]:
    return sorted(DATASET_REGISTRY.keys())
