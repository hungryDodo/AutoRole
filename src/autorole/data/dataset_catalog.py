"""Lightweight registry for the real-data multi-task route.

This module deliberately does not download, parse, or normalize data.  It gives
orchestration code one stable place to discover dataset semantics and to fail
clearly when a required local source bundle is absent or incomplete.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from autorole.data.paths import resolve_data_root


PRETRAINING_TASKS = (
    "masked_reconstruction",
    "next_window_forecast",
    "cross_sensor_prediction",
    "contrastive_alignment",
)


@dataclass(frozen=True)
class ArtifactPattern:
    """One acceptable local representation of a required source artifact."""

    relative_pattern: str
    min_matches: int = 1

    def __post_init__(self) -> None:
        path = Path(self.relative_pattern)
        if (
            not self.relative_pattern
            or path.is_absolute()
            or ".." in path.parts
            or self.min_matches <= 0
        ):
            raise ValueError("artifact patterns must be relative and have a positive count")

    @property
    def is_glob(self) -> bool:
        return any(character in self.relative_pattern for character in "*?[")

    def matches(self, dataset_root: Path) -> tuple[Path, ...]:
        if self.is_glob:
            matches = tuple(
                sorted(path for path in dataset_root.glob(self.relative_pattern) if path.is_file())
            )
        else:
            path = dataset_root / self.relative_pattern
            matches = (path,) if path.is_file() else ()
        return matches

    def describe(self) -> str:
        suffix = "" if self.min_matches == 1 else f" (at least {self.min_matches} matches)"
        return f"{self.relative_pattern}{suffix}"


@dataclass(frozen=True)
class ArtifactRequirement:
    """A logical artifact which may be stored in any one supported layout."""

    name: str
    alternatives: tuple[ArtifactPattern, ...]

    def __post_init__(self) -> None:
        if not self.name or not self.alternatives:
            raise ValueError("artifact requirements need a name and alternatives")


@dataclass(frozen=True)
class ArtifactMatch:
    pattern: str
    paths: tuple[Path, ...]

    @property
    def count(self) -> int:
        return len(self.paths)


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    title: str
    root_dirs: tuple[str, ...]
    modalities: tuple[str, ...]
    node_semantics: str
    split_unit: str
    supervised_tasks: tuple[str, ...]
    requirements: tuple[ArtifactRequirement, ...]
    source_page: str
    pretraining_tasks: tuple[str, ...] = PRETRAINING_TASKS

    @property
    def tasks(self) -> tuple[str, ...]:
        return self.pretraining_tasks + self.supervised_tasks

    def expected_paths(self, data_root: str | Path) -> tuple[str, ...]:
        prefix = Path(data_root) / self.root_dirs[0]
        return tuple(
            str(prefix / alternative.relative_pattern)
            for requirement in self.requirements
            for alternative in requirement.alternatives
        )


@dataclass(frozen=True)
class DatasetAvailability:
    spec: DatasetSpec
    data_root: Path
    dataset_root: Path
    available: bool
    matched: Mapping[str, ArtifactMatch]
    missing: tuple[str, ...]

    def explain(self) -> str:
        if self.available:
            details = ", ".join(
                f"{name}={match.count}" for name, match in self.matched.items()
            )
            return f"{self.spec.title} is available under {self.dataset_root} ({details})"
        missing = []
        for requirement in self.spec.requirements:
            if requirement.name not in self.missing:
                continue
            expected = " or ".join(
                str(Path(self.spec.root_dirs[0]) / alternative.describe())
                for alternative in requirement.alternatives
            )
            missing.append(f"{requirement.name}: {expected}")
        return (
            f"{self.spec.title} is unavailable under data root {self.data_root}; "
            f"missing {'; '.join(missing)}. Supply the dataset locally; this registry "
            "does not download data."
        )


class DatasetUnavailableError(FileNotFoundError):
    """Raised when a registered dataset lacks a complete supported source layout."""


def _file(path: str) -> ArtifactPattern:
    return ArtifactPattern(path)


def _files(path: str, count: int) -> ArtifactPattern:
    return ArtifactPattern(path, min_matches=count)


def _requirement(name: str, *alternatives: ArtifactPattern) -> ArtifactRequirement:
    return ArtifactRequirement(name, tuple(alternatives))


_SPECS = (
    DatasetSpec(
        dataset_id="opportunity",
        title="UCI OPPORTUNITY Activity Recognition",
        root_dirs=("opportunity",),
        modalities=("accelerometer", "gyroscope", "magnetometer", "orientation"),
        node_semantics="five_native_upper_body_imu_locations",
        split_unit="subject_run",
        supervised_tasks=(
            "activity_classification",
            "locomotion_classification",
            "sensor_dropout_reconstruction",
        ),
        requirements=(
            _requirement(
                "official_archive",
                _file("_downloads/opportunity_activity_recognition.zip"),
                _file("opportunity_activity_recognition.zip"),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition",
    ),
    DatasetSpec(
        dataset_id="intel_lab",
        title="Intel Berkeley Research Lab Sensor Data",
        root_dirs=("intel_lab_data", "intel_lab"),
        modalities=("temperature", "humidity", "light", "battery_voltage"),
        node_semantics="native_spatial_motes_with_registered_coordinates",
        split_unit="time_segment_and_mote",
        supervised_tasks=(
            "masked_field_reconstruction",
            "environmental_forecast",
            "event_detection",
            "event_localization",
        ),
        requirements=(
            _requirement("readings", _file("data.txt"), _file("data.txt.gz")),
            _requirement("mote_locations", _file("mote_locs.txt")),
            _requirement("average_connectivity", _file("connectivity.txt")),
        ),
        source_page="https://db.csail.mit.edu/labdata/labdata.html",
    ),
    DatasetSpec(
        dataset_id="pamap2",
        title="UCI PAMAP2 Physical Activity Monitoring",
        root_dirs=("pamap2", "PAMAP2"),
        modalities=(
            "accelerometer",
            "gyroscope",
            "magnetometer",
            "heart_rate",
            "temperature",
        ),
        node_semantics="body_worn_imu_locations_plus_heart_rate",
        split_unit="subject_recording",
        supervised_tasks=("activity_classification", "activity_intensity_regression"),
        requirements=(
            _requirement(
                "raw_recordings",
                _file("_downloads/pamap2+physical+activity+monitoring.zip"),
                _file("_downloads/PAMAP2_Dataset.zip"),
                _files("PAMAP2_Dataset/Protocol/subject*.dat", 9),
                _files("Protocol/subject*.dat", 9),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring",
    ),
    DatasetSpec(
        dataset_id="mhealth",
        title="UCI MHEALTH Mobile Health",
        root_dirs=("mhealth", "MHEALTH"),
        modalities=("accelerometer", "gyroscope", "magnetometer", "electrocardiogram"),
        node_semantics="three_native_body_worn_sensor_locations_plus_chest_ecg",
        split_unit="subject_recording",
        supervised_tasks=("activity_classification", "activity_intensity_regression"),
        requirements=(
            _requirement(
                "official_archive",
                _file("_downloads/mhealth+dataset.zip"),
                _file("mhealth+dataset.zip"),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/319/mhealth+dataset",
    ),
    DatasetSpec(
        dataset_id="dsads",
        title="UCI Daily and Sports Activities",
        root_dirs=("dsads",),
        modalities=("accelerometer", "gyroscope", "magnetometer"),
        node_semantics="five_synchronized_identical_xsens_mtx_body_locations",
        split_unit="subject_activity_recording",
        supervised_tasks=(
            "masked_reconstruction",
            "motion_forecast",
            "activity_classification",
        ),
        requirements=(
            _requirement(
                "official_archive",
                _file("_downloads/daily+and+sports+activities.zip"),
            ),
        ),
        source_page=(
            "https://archive.ics.uci.edu/dataset/256/"
            "daily+and+sports+activities"
        ),
    ),
    DatasetSpec(
        dataset_id="daphnet_fog",
        title="UCI Daphnet Freezing of Gait",
        root_dirs=("daphnet_fog", "DAPHNET"),
        modalities=("accelerometer",),
        node_semantics="three_native_body_worn_accelerometer_locations",
        split_unit="subject_recording",
        supervised_tasks=(
            "freezing_of_gait_detection",
            "freezing_event_onset_detection",
        ),
        requirements=(
            _requirement(
                "official_archive",
                _file("_downloads/daphnet+freezing+of+gait.zip"),
                _file("daphnet+freezing+of+gait.zip"),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
    ),
    DatasetSpec(
        dataset_id="wesad",
        title="UCI WESAD Wearable Stress and Affect Detection",
        root_dirs=("wesad", "WESAD"),
        modalities=(
            "electrocardiogram",
            "electrodermal_activity",
            "electromyogram",
            "respiration",
            "temperature",
            "accelerometer",
        ),
        node_semantics="chest_and_wrist_wearable_sensor_locations",
        split_unit="subject_session",
        supervised_tasks=("stress_classification", "affect_classification"),
        requirements=(
            _requirement(
                "subject_recordings",
                _file("_downloads/WESAD.zip"),
                _file("_downloads/wesad.zip"),
                _files("S*/S*.pkl", 15),
                _files("WESAD/S*/S*.pkl", 15),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection",
    ),
    DatasetSpec(
        dataset_id="metropt3",
        title="UCI MetroPT-3 Air Production Unit Dataset",
        root_dirs=("metropt3", "metropt_3"),
        modalities=("pressure", "temperature", "motor_current", "digital_state"),
        node_semantics="one_physical_apu_with_fifteen_local_channels",
        split_unit="chronological_failure_safe_segment",
        supervised_tasks=("anomaly_detection", "failure_forecast", "regression"),
        requirements=(
            _requirement(
                "official_archive",
                _file("_downloads/metropt_3_dataset.zip"),
                _file("metropt_3_dataset.zip"),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/791/metropt+3+dataset",
    ),
    DatasetSpec(
        dataset_id="freiburg_weather",
        title="Freiburg Street-Level Weather Station Network",
        root_dirs=("freiburg_weather",),
        modalities=("temperature", "relative_humidity"),
        node_semantics=(
            "forty_one_native_weather_stations_with_coordinates_and_lcz_but_no_radio_topology"
        ),
        split_unit="chronological_day_or_month",
        supervised_tasks=(
            "masked_field_reconstruction",
            "environmental_forecast",
            "station_gap_recovery",
        ),
        requirements=(
            _requirement(
                "hourly_temperature_humidity",
                _file(
                    "_downloads/Freiburg_AWS_20220901_20230831_"
                    "gap_filled_data_ta_rh_Plein_et_al.csv"
                ),
            ),
            _requirement(
                "station_metadata",
                _file(
                    "_downloads/Freiburg-Street-Level-Weather-Station-"
                    "Network-MetaData-V1-0.csv"
                ),
            ),
        ),
        source_page="https://zenodo.org/records/12732565",
    ),
    DatasetSpec(
        dataset_id="lora_gps_gateway",
        title="LoRa Signal Quality and GPS Positioning Time Series",
        root_dirs=("lora_gps_gateway",),
        modalities=("rssi", "snr", "gps", "spreading_factor"),
        node_semantics=(
            "three_passive_lora_gateways_with_same_packet_reception_outcomes"
        ),
        split_unit="device_contiguous_session",
        supervised_tasks=(
            "gateway_reception_prediction",
            "exact_k1_gateway_listen_selection",
        ),
        requirements=(
            _requirement(
                "gateway_signal_quality_csv",
                _file("_downloads/dataset.csv"),
            ),
        ),
        source_page="https://zenodo.org/records/13835721",
    ),
    DatasetSpec(
        dataset_id="aerpaw_lorawan",
        title="AERPAW LoRaWAN Gateway Performance and Vehicle Tracking",
        root_dirs=("aerpaw_lorawan",),
        modalities=("rssi", "snr", "gps", "data_rate", "packet_delivery"),
        node_semantics=(
            "six_passive_gateway_receivers_for_one_mobile_transmitter_not_peer_nodes"
        ),
        split_unit="chronological_packet_or_data_rate_cycle",
        supervised_tasks=(
            "gateway_reception_prediction",
            "link_model_calibration",
            "retrospective_exact_k1_gateway_screen",
        ),
        requirements=(
            _requirement(
                "official_archive",
                _file(
                    "_downloads/LoRaWAN_Gateway_Performance_and_"
                    "Vehicle_Tracking_Data.7z"
                ),
            ),
            _requirement(
                "sigmf_metadata",
                _file("_downloads/extracted/LoRa_meta.sigmf-meta"),
            ),
            _requirement(
                "sigmf_data",
                _file("_downloads/extracted/LoRa_data.sigmf-data"),
            ),
            _requirement(
                "failed_packets",
                _file("_downloads/extracted/failed_tx_packages.csv"),
            ),
            _requirement(
                "gateway_count_table",
                _file("_downloads/extracted/Gateway-dataRate-pk-Table.csv"),
            ),
        ),
        source_page="https://datadryad.org/dataset/doi:10.5061/dryad.w0vt4b939",
    ),
    DatasetSpec(
        dataset_id="uci_hydraulic",
        title="UCI Condition Monitoring of Hydraulic Systems",
        root_dirs=("uci_hydraulic",),
        modalities=("pressure",),
        node_semantics="six_native_pressure_sensors_without_measured_radio_topology",
        split_unit="complete_profile_run",
        supervised_tasks=(
            "condition_classification",
            "leakage_classification",
            "pressure_regression",
        ),
        requirements=(
            _requirement(
                "official_archive",
                _file("_downloads/condition_monitoring_hydraulic.zip"),
            ),
        ),
        source_page="https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems",
    ),
)

DATASET_IDS = tuple(spec.dataset_id for spec in _SPECS)
DATASET_REGISTRY: Mapping[str, DatasetSpec] = MappingProxyType(
    {spec.dataset_id: spec for spec in _SPECS}
)
_ALIASES = MappingProxyType(
    {
        "intel": "intel_lab",
        "intel_lab_data": "intel_lab",
        "metropt": "metropt3",
        "metropt-3": "metropt3",
        "uci_metropt3": "metropt3",
        "hydraulic": "uci_hydraulic",
        "uci_hydraulic_six_pressure": "uci_hydraulic",
        "uci_opportunity": "opportunity",
        "pamap2_physical_activity": "pamap2",
        "daphnet": "daphnet_fog",
        "daphnet_freezing_of_gait": "daphnet_fog",
        "lora_gateway": "lora_gps_gateway",
        "aerpaw": "aerpaw_lorawan",
    }
)


def dataset_spec(dataset_id: str) -> DatasetSpec:
    key = str(dataset_id).strip().lower()
    key = _ALIASES.get(key, key)
    try:
        return DATASET_REGISTRY[key]
    except KeyError as exc:
        available = ", ".join(DATASET_IDS)
        raise KeyError(
            f"unknown dataset {dataset_id!r}; available datasets: {available}"
        ) from exc


def _resolve_dataset_root(spec: DatasetSpec, data_root: Path) -> Path:
    if data_root.is_dir():
        by_lower_name = {child.name.lower(): child for child in data_root.iterdir()}
        for root_name in spec.root_dirs:
            direct = data_root / root_name
            if direct.is_dir():
                return direct
            insensitive = by_lower_name.get(root_name.lower())
            if insensitive is not None and insensitive.is_dir():
                return insensitive
    return data_root / spec.root_dirs[0]


def probe_dataset(
    dataset_id: str, data_root: str | Path | None = None
) -> DatasetAvailability:
    spec = dataset_spec(dataset_id)
    root = resolve_data_root() if data_root is None else Path(data_root)
    dataset_root = _resolve_dataset_root(spec, root)
    matched: dict[str, ArtifactMatch] = {}
    missing: list[str] = []
    for requirement in spec.requirements:
        selected: ArtifactMatch | None = None
        for alternative in requirement.alternatives:
            paths = alternative.matches(dataset_root)
            if len(paths) >= alternative.min_matches:
                selected = ArtifactMatch(alternative.relative_pattern, paths)
                break
        if selected is None:
            missing.append(requirement.name)
        else:
            matched[requirement.name] = selected
    return DatasetAvailability(
        spec=spec,
        data_root=root,
        dataset_root=dataset_root,
        available=not missing,
        matched=MappingProxyType(matched),
        missing=tuple(missing),
    )


def probe_registered_datasets(
    data_root: str | Path | None = None,
) -> Mapping[str, DatasetAvailability]:
    return MappingProxyType(
        {dataset_id: probe_dataset(dataset_id, data_root) for dataset_id in DATASET_IDS}
    )


def require_dataset(
    dataset_id: str, data_root: str | Path | None = None
) -> DatasetAvailability:
    availability = probe_dataset(dataset_id, data_root)
    if not availability.available:
        raise DatasetUnavailableError(availability.explain())
    return availability


__all__ = [
    "ArtifactMatch",
    "ArtifactPattern",
    "ArtifactRequirement",
    "DATASET_IDS",
    "DATASET_REGISTRY",
    "DatasetAvailability",
    "DatasetSpec",
    "DatasetUnavailableError",
    "PRETRAINING_TASKS",
    "dataset_spec",
    "probe_dataset",
    "probe_registered_datasets",
    "require_dataset",
]
