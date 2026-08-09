"""UCI MetroPT-3 single-APU time-series adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from autorole.data.paths import dataset_dir
from autorole.data.types import (
    SensorGraphData,
    SplitInfo,
    validated_split_info,
)


ARCHIVE_NAME = "metropt_3_dataset.zip"
ARCHIVE_SHA256 = (
    "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"
)
CSV_MEMBER = "MetroPT3(AirCompressor).csv"
CHANNELS = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)
ANALOGUE_CHANNELS = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Motor_current",
    "Oil_temperature",
)
DIGITAL_CHANNELS = (
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)
PUBLISHER_FEATURE_ORDER = (*ANALOGUE_CHANNELS, *DIGITAL_CHANNELS)
NORMALIZATION_PROFILE = "metropt3_semantics_q7_v1"
OFFICIAL_DATA_SHAPE = (1_516_948, 1, 15)
OFFICIAL_TRAIN_SPLIT_SHA256 = (
    "21af1e1c9887a0089bd81b84e84beb3b6c1bc31c44cb34d93fcd0c647c4673a6"
)
OFFICIAL_TRANSFORM_SHA256 = (
    "7d5e0b95b0b2de4439b47c7a627ab7603163a68ac8b6290aafebc0fe1f59b3ff"
)
DESCRIPTION_MEMBER = "Data Description_Metro.pdf"
DESCRIPTION_SHA256 = (
    "b00fac0e8899854078309bef4adaa480d82ecf14dc81c5097c3646973e824127"
)
FAILURE_INTERVALS = (
    (1, "2020-04-18 00:00:00", "2020-04-18 23:59:00", "air_leak_high_stress"),
    (2, "2020-05-29 23:30:00", "2020-05-30 06:00:00", "air_leak_high_stress"),
    (3, "2020-06-05 10:00:00", "2020-06-07 14:30:00", "air_leak_high_stress"),
    (4, "2020-07-15 14:30:00", "2020-07-15 19:00:00", "air_leak_high_stress"),
)
TRAIN_END = np.datetime64("2020-03-01T00:00:00", "ns")
VALIDATION_END = np.datetime64("2020-05-01T00:00:00", "ns")


def metropt3_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "metropt3")


def discover_metropt3_archive(data_root: str | Path | None = None) -> Path:
    root = metropt3_root(data_root)
    candidates = (root / "_downloads" / ARCHIVE_NAME, root / ARCHIVE_NAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{ARCHIVE_NAME} was not found under {root}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_member_sha256(archive: Path, member: str) -> str:
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as bundle:
        if member not in bundle.namelist():
            raise ValueError(f"MetroPT-3 archive is missing {member}")
        with bundle.open(member) as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: dict | list) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _semantic_schema() -> dict:
    return {
        "source": "publisher_pdf_feature_ordinals_and_csv_storage_header",
        "publisher_feature_order": [
            {"ordinal": index + 1, "name": name}
            for index, name in enumerate(PUBLISHER_FEATURE_ORDER)
        ],
        "storage_channel_order": [
            {"index": index, "name": name} for index, name in enumerate(CHANNELS)
        ],
        "channel_semantics": [
            {
                "name": name,
                "kind": "analogue" if name in ANALOGUE_CHANNELS else "binary_digital",
            }
            for name in CHANNELS
        ],
    }


def validate_metropt3_semantic_contract(
    contract: dict,
    channel_names: list[str],
    metadata: dict | None,
    data_shape: tuple[int, ...] | None,
) -> None:
    expected_schema = _semantic_schema()
    if contract.get("profile") != NORMALIZATION_PROFILE:
        raise ValueError("MetroPT normalization profile is unsupported")
    if contract.get("train_split_sha256") != OFFICIAL_TRAIN_SPLIT_SHA256:
        raise ValueError("MetroPT normalization train split is unsupported")
    if contract.get("transform_sha256") != OFFICIAL_TRANSFORM_SHA256:
        raise ValueError("MetroPT normalization transform is unsupported")
    if channel_names != list(CHANNELS):
        raise ValueError("MetroPT normalization channel order is unsupported")
    if data_shape != OFFICIAL_DATA_SHAPE:
        raise ValueError("MetroPT normalization data shape is unsupported")
    if contract.get("semantic_schema") != expected_schema:
        raise ValueError("MetroPT semantic schema does not match the publisher contract")
    if contract.get("semantic_source") != {
        "archive_sha256": ARCHIVE_SHA256,
        "document_member": DESCRIPTION_MEMBER,
        "document_sha256": DESCRIPTION_SHA256,
    }:
        raise ValueError("MetroPT normalization source hashes are unsupported")
    if not isinstance(metadata, dict) or metadata.get("dataset") != "uci_metropt3_apu":
        raise ValueError("MetroPT normalization is missing dataset provenance")
    source = metadata.get("source")
    if (
        not isinstance(source, dict)
        or source.get("archive_sha256") != ARCHIVE_SHA256
        or source.get("archive_member") != CSV_MEMBER
        or source.get("retention")
        != "verified_official_zip_read_directly_no_extracted_csv_duplicate"
    ):
        raise ValueError("MetroPT normalization source provenance is inconsistent")
    if metadata.get("channel_semantics") != expected_schema["channel_semantics"]:
        raise ValueError("MetroPT metadata channel semantics are inconsistent")
    if (
        metadata.get("node_construction")
        != "one_physical_apu_device_with_fifteen_local_channels"
        or metadata.get("split_protocol")
        != "february_train_march_april_validation_may_onward_test"
        or metadata.get("normalization_fit_split") != "train_only_february"
        or metadata.get("publisher_claimed_sampling_hz") != 1.0
        or metadata.get("observed_median_period_seconds") != 10.0
    ):
        raise ValueError("MetroPT normalization metadata contract is inconsistent")


def _source_provenance(root: Path, archive: Path, archive_sha256: str) -> dict:
    manifest_path = root / "download_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    return {
        "archive": str(archive),
        "archive_sha256": archive_sha256,
        "archive_member": CSV_MEMBER,
        "download_manifest": str(manifest_path) if manifest is not None else None,
        "retention": "verified_official_zip_read_directly_no_extracted_csv_duplicate",
    }


def _read_frame(archive: Path, max_rows: int | None) -> pd.DataFrame:
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive")
    with zipfile.ZipFile(archive) as bundle:
        if CSV_MEMBER not in bundle.namelist():
            raise ValueError(f"MetroPT-3 archive is missing {CSV_MEMBER}")
        with bundle.open(CSV_MEMBER) as source:
            return pd.read_csv(
                source,
                usecols=["timestamp", *CHANNELS],
                nrows=max_rows,
                low_memory=False,
            )


def _time_split(timestamps: np.ndarray) -> tuple[SplitInfo, np.ndarray]:
    train = np.flatnonzero(timestamps < TRAIN_END).astype(np.int64)
    val = np.flatnonzero(
        (timestamps >= TRAIN_END) & (timestamps < VALIDATION_END)
    ).astype(np.int64)
    test = np.flatnonzero(timestamps >= VALIDATION_END).astype(np.int64)
    split = validated_split_info(SplitInfo(train=train, val=val, test=test), len(timestamps))
    if min(len(split.train), len(split.val), len(split.test)) == 0:
        raise ValueError(
            "MetroPT-3 preprocessing requires rows spanning train, validation, and test; "
            "do not use a prefix-only max_rows smoke"
        )
    assignment = np.full(len(timestamps), -1, dtype=np.int8)
    for split_id, name in enumerate(("train", "val", "test")):
        assignment[getattr(split, name)] = split_id
    if np.any(assignment < 0):
        raise ValueError("MetroPT-3 split does not cover every timestamp")
    return split, assignment


def _failure_labels(timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    failure_id = np.zeros(len(timestamps), dtype=np.int8)
    for identifier, start, stop, _ in FAILURE_INTERVALS:
        selected = (
            (timestamps >= np.datetime64(start, "ns"))
            & (timestamps <= np.datetime64(stop, "ns"))
        )
        if np.any(failure_id[selected]):
            raise ValueError("MetroPT-3 published failure intervals overlap")
        failure_id[selected] = int(identifier)
    event = (failure_id > 0).astype(np.int8)[:, None]
    return event, failure_id


def _sequence_resets(timestamps: np.ndarray, assignment: np.ndarray) -> list[int]:
    time_ns = timestamps.astype("datetime64[ns]").astype(np.int64)
    deltas = np.diff(time_ns) / 1_000_000_000.0
    if np.any(deltas <= 0):
        raise ValueError("MetroPT-3 timestamps must be strictly increasing")
    reset = np.r_[
        True,
        (deltas > 15.0) | (assignment[1:] != assignment[:-1]),
    ]
    return np.flatnonzero(reset).astype(int).tolist()


def _split_segment_ids(
    resets: list[int], assignment: np.ndarray
) -> dict[str, list[str]]:
    reset_set = set(resets)
    split_changes = (np.flatnonzero(assignment[1:] != assignment[:-1]) + 1).tolist()
    if not set(split_changes) <= reset_set:
        raise ValueError("MetroPT-3 sequence group crosses a split boundary")
    result = {"train": [], "val": [], "test": []}
    names = ("train", "val", "test")
    for segment, start in enumerate(resets):
        result[names[int(assignment[start])]].append(f"segment_{segment:06d}")
    return result


def load_metropt3_dataset(
    data_root: str | Path | None = None,
    *,
    max_rows: int | None = None,
    expected_archive_sha256: str | None = None,
    normalization_profile: str | None = None,
) -> SensorGraphData:
    """Load one physical APU device with fifteen local channels.

    Channels are not promoted to physical agents. Optional multi-agent experiments
    must derive explicitly synthetic causal views after this source artifact exists.
    """

    root = metropt3_root(data_root)
    archive = discover_metropt3_archive(data_root)
    archive_sha256 = _sha256(archive)
    if expected_archive_sha256 and archive_sha256 != expected_archive_sha256:
        raise ValueError(f"MetroPT-3 archive SHA-256 mismatch: {archive_sha256}")
    description_sha256 = _archive_member_sha256(archive, DESCRIPTION_MEMBER)
    if archive_sha256 == ARCHIVE_SHA256 and description_sha256 != DESCRIPTION_SHA256:
        raise ValueError(
            f"MetroPT-3 description PDF SHA-256 mismatch: {description_sha256}"
        )
    official_source = (
        archive_sha256 == ARCHIVE_SHA256 and description_sha256 == DESCRIPTION_SHA256
    )
    selected_profile = normalization_profile or (
        NORMALIZATION_PROFILE if official_source else "mixed_analogue_binary_q7_v1"
    )
    if selected_profile not in {
        NORMALIZATION_PROFILE,
        "mixed_analogue_binary_q7_v1",
    }:
        raise ValueError(f"unsupported MetroPT normalization profile: {selected_profile!r}")
    if selected_profile == NORMALIZATION_PROFILE and not official_source:
        raise ValueError("official MetroPT normalization requires the pinned archive and PDF")
    frame = _read_frame(archive, max_rows)
    parsed_time = pd.to_datetime(frame["timestamp"], errors="coerce")
    if parsed_time.isna().any():
        raise ValueError("MetroPT-3 contains an unparseable timestamp")
    timestamps = parsed_time.to_numpy(dtype="datetime64[ns]")
    split, assignment = _time_split(timestamps)

    numeric = frame.loc[:, CHANNELS].apply(pd.to_numeric, errors="coerce")
    raw = numeric.to_numpy(dtype=np.float32)
    finite = np.isfinite(raw)
    x = np.where(finite, raw, 0.0).astype(np.float32)[:, None, :]
    mask = finite.astype(np.float32)[:, None, :]
    event, failure_id = _failure_labels(timestamps)
    resets = _sequence_resets(timestamps, assignment)
    split_segments = _split_segment_ids(resets, assignment)
    time_ns = timestamps.astype(np.int64)
    observed_period = float(np.median(np.diff(time_ns)) / 1_000_000_000.0)
    split_counts = {
        name: {
            "steps": int(len(getattr(split, name))),
            "reported_failure_steps": int(event[getattr(split, name)].sum()),
        }
        for name in ("train", "val", "test")
    }
    data = SensorGraphData(
        x=x,
        mask=mask,
        timestamps=timestamps,
        node_ids=["MetroPT3_APU"],
        channel_names=list(CHANNELS),
        coords=None,
        edge_index=None,
        labels={"event": event, "failure_id": failure_id},
        metadata={
            "dataset": "uci_metropt3_apu",
            "source_page": "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset",
            "doi": "10.24432/C5VW3R",
            "license": "CC BY 4.0",
            "source": _source_provenance(root, archive, archive_sha256),
            "node_construction": "one_physical_apu_device_with_fifteen_local_channels",
            "channel_semantics": [
                {
                    "name": name,
                    "kind": "analogue" if name in ANALOGUE_CHANNELS else "binary_digital",
                }
                for name in CHANNELS
            ],
            "publisher_claimed_sampling_hz": 1.0,
            "observed_median_period_seconds": observed_period,
            "expected_period_seconds": 10.0,
            "sequence_reset_indices": resets,
            "sequence_segment_count": int(len(resets)),
            "group_id_source": "contiguous_timestamp_runs_cut_at_gaps_and_split_boundaries",
            "split_groups": split_segments,
            "split_protocol": "february_train_march_april_validation_may_onward_test",
            "split_recommendation_relation": "preserves_uci_first_month_training_recommendation",
            "split_counts": split_counts,
            "normalization_fit_split": "train_only_february",
            "missingness_provenance": (
                "mask_from_nonfinite_or_unparseable_source_csv_values;"
                "uci_source_page_reports_no_missing_values"
            ),
            "missing_count_by_channel": {
                name: int((~finite[:, index]).sum())
                for index, name in enumerate(CHANNELS)
            },
            "label_provenance": "uci_dataset_791_published_company_failure_report_intervals",
            "failure_intervals": [
                {"id": identifier, "start": start, "stop": stop, "kind": kind}
                for identifier, start, stop, kind in FAILURE_INTERVALS
            ],
            "failure_label_claim_scope": (
                "reported_interval_indicator_not_exhaustive_sample_level_ground_truth;"
                "publisher_local_timezone_unspecified;inclusive_interval_endpoints"
            ),
            "task_scope": "anomaly_detection_prediction_and_masked_completion_not_vibration",
            "coordinate_provenance": "absent_single_apu_device",
            "physical_topology_provenance": "absent_single_apu_device",
            "topology_claim": (
                "optional_causal_virtual_views_and_connected_policy_graph_are_not_"
                "physical_nodes_or_topology"
            ),
        },
        split=split,
    )
    semantics = {
        name: "analogue" if name in ANALOGUE_CHANNELS else "binary_digital"
        for name in CHANNELS
    }
    semantic_schema = _semantic_schema()
    normalization = data.fit_normalization(
        method="mixed_q7_semantic",
        percentile=99.9,
        q7_target=0.95,
        channel_semantics=semantics,
        normalization_profile=selected_profile,
        contract_extensions={
            "semantic_source": {
                "archive_sha256": archive_sha256,
                "document_member": DESCRIPTION_MEMBER,
                "document_sha256": description_sha256,
            },
            "semantic_schema": semantic_schema,
            "semantic_schema_sha256": _canonical_sha256(semantic_schema),
        },
    )
    return data


__all__ = [
    "ARCHIVE_NAME",
    "ARCHIVE_SHA256",
    "ANALOGUE_CHANNELS",
    "CHANNELS",
    "CSV_MEMBER",
    "DESCRIPTION_MEMBER",
    "DESCRIPTION_SHA256",
    "DIGITAL_CHANNELS",
    "FAILURE_INTERVALS",
    "NORMALIZATION_PROFILE",
    "OFFICIAL_DATA_SHAPE",
    "OFFICIAL_TRAIN_SPLIT_SHA256",
    "OFFICIAL_TRANSFORM_SHA256",
    "PUBLISHER_FEATURE_ORDER",
    "discover_metropt3_archive",
    "load_metropt3_dataset",
    "metropt3_root",
    "validate_metropt3_semantic_contract",
]
