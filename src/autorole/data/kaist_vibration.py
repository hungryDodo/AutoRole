"""KAIST rotating-machine vibration adapter with file/torque-safe splits."""

from __future__ import annotations

from io import BytesIO
import hashlib
from pathlib import Path
import re
import zipfile

import numpy as np

from autorole.data.paths import dataset_dir
from autorole.data.types import SensorGraphData, SplitInfo


ARCHIVE_NAME = "vibration.zip"
NODE_IDS = ("Point1", "Point2", "Point3", "Point4")
FEATURE_NAMES = (
    "rms_g",
    "peak_abs_g",
    "crest_factor",
    "kurtosis",
    "zero_crossing_rate",
    "spectral_centroid_nyquist",
    "low_band_energy_ratio",
    "high_band_energy_ratio",
)
FAULT_FAMILIES = {"Normal": 0, "BPFI": 1, "BPFO": 2, "Misalign": 3, "Unbalance": 4}
_MEMBER = re.compile(
    r"^(?P<torque>[024])Nm_(?P<family>BPFI|BPFO|Misalign|Normal|Unbal(?:a|al)nce)"
    r"(?:_(?P<severity>[^.]+))?\.mat$"
)


def kaist_root(data_root: str | Path | None = None) -> Path:
    return dataset_dir(data_root, "kaist_rotating_v6")


def discover_kaist_archive(data_root: str | Path | None = None) -> Path:
    root = kaist_root(data_root)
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


def parse_member_name(name: str) -> dict[str, object]:
    base = Path(name).name
    match = _MEMBER.match(base)
    if match is None:
        raise ValueError(f"unexpected KAIST member name: {name}")
    raw_family = match.group("family")
    family = "Unbalance" if raw_family.startswith("Unbal") else raw_family
    return {
        "member": name,
        "torque_nm": int(match.group("torque")),
        "family": family,
        "family_id": FAULT_FAMILIES[family],
        "severity": match.group("severity") or "normal",
    }


def vibration_features(values: np.ndarray, window_samples: int) -> np.ndarray:
    """Compute bounded time/frequency features as ``[window,node,feature]``."""

    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != len(NODE_IDS):
        raise ValueError("KAIST Signal.y_values.values must have four columns")
    if window_samples < 16:
        raise ValueError("window_samples must be at least 16")
    windows = values.shape[0] // int(window_samples)
    if windows == 0:
        raise ValueError("signal is shorter than one feature window")
    block = values[: windows * window_samples].reshape(
        windows, window_samples, len(NODE_IDS)
    )
    block = block.astype(np.float32, copy=False)
    centered = block - block.mean(axis=1, keepdims=True)
    epsilon = np.float32(1e-8)
    rms = np.sqrt(np.mean(block * block, axis=1))
    peak = np.max(np.abs(block), axis=1)
    crest = peak / np.maximum(rms, epsilon)
    variance = np.mean(centered * centered, axis=1)
    kurtosis = np.mean(centered**4, axis=1) / np.maximum(variance**2, epsilon)
    zero_crossing = np.mean(
        np.signbit(centered[:, 1:]) != np.signbit(centered[:, :-1]), axis=1
    )
    spectrum = np.fft.rfft(centered, axis=1)
    power = np.asarray(spectrum.real**2 + spectrum.imag**2, dtype=np.float32)
    power[:, 0] = 0.0
    energy = np.maximum(power.sum(axis=1), epsilon)
    normalized_frequency = np.linspace(0.0, 1.0, power.shape[1], dtype=np.float32)
    centroid = (power * normalized_frequency[None, :, None]).sum(axis=1) / energy
    low = power[:, normalized_frequency <= 0.2].sum(axis=1) / energy
    high = power[:, normalized_frequency >= 0.6].sum(axis=1) / energy
    return np.stack(
        (rms, peak, crest, kurtosis, zero_crossing, centroid, low, high), axis=-1
    ).astype(np.float32)


def _load_signal(stream: BytesIO) -> tuple[np.ndarray, float]:
    try:
        from scipy.io import loadmat
    except ImportError as error:
        raise RuntimeError(
            "KAIST MATLAB preprocessing requires `uv sync --extra kaist`"
        ) from error
    signal = loadmat(stream, simplify_cells=True, variable_names=["Signal"])["Signal"]
    values = np.asarray(signal["y_values"]["values"])
    increment = float(signal["x_values"]["increment"])
    declared = int(signal["x_values"]["number_of_values"])
    if values.shape != (declared, len(NODE_IDS)):
        raise ValueError("KAIST declared sample count or channel count is inconsistent")
    return values, increment


def _torque_split(torque_by_time: np.ndarray) -> SplitInfo:
    expected = {0, 2, 4}
    observed = set(int(value) for value in np.unique(torque_by_time))
    if observed != expected:
        raise ValueError(f"torque holdout needs {sorted(expected)}, observed {sorted(observed)}")
    return SplitInfo(
        train=np.flatnonzero(torque_by_time == 0).astype(np.int64),
        val=np.flatnonzero(torque_by_time == 2).astype(np.int64),
        test=np.flatnonzero(torque_by_time == 4).astype(np.int64),
    )


def _split_contract(
    split: SplitInfo,
    event: np.ndarray,
    torque: np.ndarray,
    groups_by_time: list[str],
) -> tuple[dict[str, dict[str, int]], dict[str, list[str]]]:
    """Fail closed on file leakage or a binary split without both classes."""

    groups = np.asarray(groups_by_time, dtype=object)
    events = np.asarray(event)
    torques = np.asarray(torque)
    if events.ndim != 1 or torques.shape != events.shape or groups.shape != events.shape:
        raise ValueError("KAIST split contract vectors must share one-dimensional shape")
    group_sets: dict[str, set[str]] = {}
    label_counts: dict[str, dict[str, int]] = {}
    for name, expected_torque in (("train", 0), ("val", 2), ("test", 4)):
        indices = np.asarray(getattr(split, name), dtype=np.int64)
        values = events[indices]
        observed_torque = np.unique(torques[indices])
        if observed_torque.tolist() != [expected_torque]:
            raise ValueError(
                f"KAIST {name} split must contain only {expected_torque} Nm, "
                f"observed {observed_torque.tolist()}"
            )
        positives = int(np.count_nonzero(values))
        negatives = int(values.size - positives)
        if not positives or not negatives:
            raise ValueError(f"KAIST {name} split must contain normal and fault windows")
        group_sets[name] = set(str(value) for value in groups[indices])
        group_labels: list[bool] = []
        for group in group_sets[name]:
            labels = np.unique(events[groups == group])
            if labels.size != 1:
                raise ValueError(f"KAIST source group {group!r} mixes target classes")
            group_labels.append(bool(labels[0]))
        label_counts[name] = {
            "positive": positives,
            "negative": negatives,
            "total": int(values.size),
            "positive_groups": int(sum(group_labels)),
            "negative_groups": int(len(group_labels) - sum(group_labels)),
        }
    names = tuple(group_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                raise ValueError(
                    f"KAIST source-file leakage between {left} and {right}: "
                    f"{sorted(overlap)}"
                )
    return label_counts, {
        name: sorted(values) for name, values in group_sets.items()
    }


def load_kaist_vibration_dataset(
    data_root: str | Path | None = None,
    *,
    window_samples: int = 2560,
    max_windows_per_file: int = 600,
    expected_archive_sha256: str | None = None,
) -> SensorGraphData:
    """Load four native accelerometers and hold out complete torque domains."""

    if max_windows_per_file <= 0:
        raise ValueError("max_windows_per_file must be positive")
    archive_path = discover_kaist_archive(data_root)
    archive_sha256 = _sha256(archive_path)
    if expected_archive_sha256 and archive_sha256 != expected_archive_sha256:
        raise ValueError(f"KAIST archive SHA-256 mismatch: {archive_sha256}")
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".mat"):
                records.append(parse_member_name(name))
        if len(records) != 45:
            raise ValueError(f"expected 45 KAIST MAT members, found {len(records)}")

        arrays = []
        groups_by_time: list[str] = []
        event_parts = []
        family_parts = []
        torque_parts = []
        sampling_hz = None
        for record in records:
            values, increment = _load_signal(BytesIO(archive.read(record["member"])))
            current_hz = 1.0 / increment
            if sampling_hz is None:
                sampling_hz = current_hz
            elif not np.isclose(sampling_hz, current_hz):
                raise ValueError("KAIST files have inconsistent sample intervals")
            features = vibration_features(values, window_samples)[:max_windows_per_file]
            count = len(features)
            arrays.append(features)
            groups_by_time.extend([str(record["member"])] * count)
            event_parts.append(np.full(count, record["family_id"] != 0, dtype=np.int64))
            family_parts.append(np.full(count, record["family_id"], dtype=np.int64))
            torque_parts.append(np.full(count, record["torque_nm"], dtype=np.int64))
    x = np.concatenate(arrays)
    event = np.concatenate(event_parts)
    family = np.concatenate(family_parts)
    torque = np.concatenate(torque_parts)
    split = _torque_split(torque)
    split_label_counts, split_groups = _split_contract(
        split, event, torque, groups_by_time
    )
    resets = np.flatnonzero(
        np.r_[True, np.asarray(groups_by_time[1:]) != np.asarray(groups_by_time[:-1])]
    ).tolist()
    event_nodes = np.repeat(event[:, None], len(NODE_IDS), axis=1)
    return SensorGraphData(
        x=x,
        mask=np.ones_like(x, dtype=np.float32),
        timestamps=np.arange(len(x), dtype=np.int64),
        node_ids=list(NODE_IDS),
        channel_names=list(FEATURE_NAMES),
        coords=None,
        edge_index=None,
        labels={
            "event": event_nodes,
            "fault_family": family,
            "torque_nm": torque,
        },
        metadata={
            "dataset": "kaist_rotating_machine_vibration_v6",
            "source_page": "https://data.mendeley.com/datasets/ztmf3m7h5x/6",
            "license": "CC BY 4.0",
            "source_archive": str(archive_path),
            "source_archive_sha256": archive_sha256,
            "source_members": [record["member"] for record in records],
            "node_construction": "four_native_accelerometer_measurement_points",
            "original_sampling_hz": sampling_hz,
            "window_samples": int(window_samples),
            "feature_period_seconds": float(window_samples / sampling_hz),
            "max_windows_per_file": int(max_windows_per_file),
            "sequence_reset_indices": resets,
            "groups_by_time": groups_by_time,
            "group_id_schema": "complete_source_mat_member",
            "split_groups": split_groups,
            "split_label_counts": split_label_counts,
            "split_strategy": "complete_file_torque_holdout_0_train_2_val_4_test",
            "split_claim_scope": (
                "load_domain_transfer_only; fault families and severities repeat across "
                "torques; not unseen-machine or unseen-fault-instance generalization"
            ),
            "split_paper_eligible": False,
            "recommended_replay_sampling_policy": (
                "binary_balanced_segment_then_uniform_offset"
            ),
            "label_provenance": "source filename fault family; Normal=0, all faults=1",
            "coordinate_provenance": "absent",
            "physical_topology_provenance": "absent",
            "topology_claim": "virtual_graphs_are_communication_stress_tests_not_physical_geometry",
        },
        split=split,
    )


__all__ = [
    "FEATURE_NAMES",
    "NODE_IDS",
    "discover_kaist_archive",
    "kaist_root",
    "load_kaist_vibration_dataset",
    "parse_member_name",
    "vibration_features",
]
