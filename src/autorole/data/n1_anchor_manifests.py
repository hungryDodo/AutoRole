"""Fail-closed N1 source, split, graph, and fold-normalization manifests.

The module intentionally works on caller-supplied fixtures/prepared arrays.  It does
not discover a dataset, choose a split from metrics, write artifacts, or authorize
training.  Real-source access remains a separately approved child operation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any, Final

import numpy as np


ANCHOR_INPUT_DIMS: Final[dict[str, int]] = {
    "uci_hydraulic_ps1": 1, "indoor_fire": 5, "intel_lab": 4,
}
_SPLITS: Final[tuple[str, ...]] = ("train", "val", "test")
_HEX = frozenset("0123456789abcdef")
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
PROJECT_DATA_ROOT: Final[Path] = PROJECT_ROOT / "data"
PREPARED_ROOTS: Final[dict[str, str]] = {
    "uci_hydraulic_ps1": "processed/official/uci_hydraulic_pressure",
    "indoor_fire": "processed/official/indoor_fire_detection",
    "intel_lab": "processed/official/intel_full",
}
RAW_ROOT_NAMES: Final[dict[str, str]] = {
    "uci_hydraulic_ps1": "uci_hydraulic", "indoor_fire": "indoor_fire", "intel_lab": "intel_lab_data",
}
_PREPARED_FILES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "uci_hydraulic_ps1": (("data.npz", "677db02b9f5146939c758e674bbca829631f56c6f7672c68c8dc1a10d9581970"), ("metadata.json", "2e8292568237ffb5319df3ca31a2a31add71f1d5c37c52fa1bd7435c3cb0268e")),
    "indoor_fire": (("data.npz", "75711fb4b2b250122eee1eb779cf0d9401c7164f366be2dce08b22961422ccde"), ("metadata.json", "1ecafc938c552333dc74204a197fc75de38a58bcb25262c27625b426891a362f")),
    "intel_lab": (("data.npz", "f4f5d819b59dba2681337481469e1ebe0c03ea28949c3f8ea3973ab30d4ecd7b"), ("metadata.json", "137540b03ea3d48790cd2ab90673487abe7d0c4298ca59ff9cd4fac394fe0e31")),
}
_RAW_FILES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "uci_hydraulic_ps1": (("_downloads/condition_monitoring_hydraulic.zip", "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"), ("raw/PS1.txt", "168e2e663bb511043a15a9c978b93a6e0280b27b113133d0a26f738170af39c0"), ("raw/PS2.txt", "2c283dac9a874828ac98badd172a136d52b1de580afb05311c47dc02e5e420c5"), ("raw/PS3.txt", "e671e83d99f37bcfe001fed22cb429002a9da8cad026f8abe4c1b7b284c8637f"), ("raw/PS4.txt", "fb58417e4a2c4f11d5614b31813b6942eb97f50690688d045090e3e4db2b252f"), ("raw/PS5.txt", "42b08cddc1fda06ae0b1c665e208680deb7ad1fff9b9cd9b9879a5820fdf4eca"), ("raw/PS6.txt", "9588d363210ab250cf179d930b6b8831643b55bfd8460e54374df18f37456573"), ("raw/profile.txt", "867987ca884b2f0fd607ad3918329eba887d095af2befa21122cea518eaa584a")),
    "indoor_fire": (("Indoor Fire Dataset with Distributed Multi-Sensor/indoor_fire_detection_multisensornodes_dataset.csv", "091db2c5754f432ce71bdaecb95aa4f55ab805085b5c2b73083a112320614e06"),),
    "intel_lab": (("data.txt.gz", "d99288c8f406ca6604d359ceaa0d8adfffa79e7095061a1e27dc4399f48c7225"), ("data.txt", "21d156880db48eb140390beffc18b017282777cdc41e30e665072544ecf0913e"), ("mote_locs.txt", "3865c0263110c24c40e3377690cecaa552e0575cf56cdb9f5f8bd17130b6bf04"), ("connectivity.txt", "267a2bf3fcfb911df7e6746a9aee38bfbdd124caa566e05d2466d8a11666a6d8")),
}
INTEL_NODE_IDS: Final[tuple[str, ...]] = tuple(str(value) for value in range(1, 55))
INTEL_COORDINATES: Final[tuple[tuple[float, float], ...]] = (
    (21.5, 23.0), (24.5, 20.0), (19.5, 19.0), (22.5, 15.0), (24.5, 12.0),
    (19.5, 12.0), (22.5, 8.0), (24.5, 4.0), (21.5, 2.0), (19.5, 5.0),
    (16.5, 3.0), (13.5, 1.0), (12.5, 5.0), (8.5, 6.0), (5.5, 3.0),
    (1.5, 2.0), (1.5, 8.0), (5.5, 10.0), (3.5, 13.0), (0.5, 17.0),
    (4.5, 18.0), (1.5, 23.0), (6.0, 24.0), (1.5, 30.0), (4.5, 30.0),
    (7.5, 31.0), (8.5, 26.0), (10.5, 31.0), (12.5, 26.0), (13.5, 31.0),
    (15.5, 28.0), (17.5, 31.0), (19.5, 26.0), (21.5, 30.0), (24.5, 27.0),
    (26.5, 31.0), (27.5, 26.0), (30.5, 31.0), (30.5, 26.0), (33.5, 28.0),
    (36.5, 30.0), (39.5, 30.0), (35.5, 24.0), (40.5, 22.0), (37.5, 19.0),
    (34.5, 16.0), (39.5, 14.0), (35.5, 10.0), (39.5, 6.0), (38.5, 1.0),
    (35.5, 4.0), (31.5, 6.0), (28.5, 5.0), (26.5, 2.0),
)
INTEL_COORDINATE_ARRAY_SHA256: Final[str] = "d911b8d8a7302b76f56b6831446cc2409c14af49f8d21849a72d00d8f4714919"
INTEL_EDGE_ROSTER_SHA256: Final[str] = "a719bc1f2928f026dfe264dff022df3aba4496ca09c7f989977efbf8cf8a1669"
INTEL_GRAPH_PARAMETERS: Final[dict[str, Any]] = {
    "mode": "coord_knn", "k": 4, "directed": True, "self_loops": False,
    "radius": None, "distance": "squared_euclidean_float64",
    "neighbor_order": "distance_then_source_index", "edge_order": "source_then_destination",
}


def canonical_sha256(value: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 used by all N1 manifests."""

    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash an existing input in bounded chunks; this function never writes a manifest."""

    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("source hash requires an existing regular file")
    digest = sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(candidate, flags)
    with os.fdopen(descriptor, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - _HEX:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _dataset(dataset_id: object) -> str:
    if not isinstance(dataset_id, str) or dataset_id not in ANCHOR_INPUT_DIMS:
        raise ValueError("dataset must be one of the three N1 anchors")
    return dataset_id


def _exact(value: object, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        actual = set(value) if isinstance(value, Mapping) else set()
        raise ValueError(f"{label} keys mismatch; missing={sorted(keys - actual)} extra={sorted(actual - keys)}")
    return value


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True)
class SplitSpan:
    """One complete reset-safe group; generated windows may not leave this span."""

    group_id: str
    split: str
    start: int
    stop: int
    reset_id: str


def build_source_manifest(
    dataset_id: str,
) -> dict[str, Any]:
    """Return the code-bound roster; callers cannot choose or re-sign source hashes."""

    dataset = _dataset(dataset_id)
    record: dict[str, Any] = {
        "schema": "autorole.n1.source-manifest.v1", "dataset_id": dataset,
        "raw_root_name": RAW_ROOT_NAMES[dataset], "prepared_relative_root": PREPARED_ROOTS[dataset],
        "raw_files": [{"relative_path": path, "sha256": digest} for path, digest in _RAW_FILES[dataset]],
        "prepared_files": [{"relative_path": path, "sha256": digest} for path, digest in _PREPARED_FILES[dataset]],
    }
    record["manifest_sha256"] = canonical_sha256(record)
    validate_source_manifest(record)
    return record


def validate_source_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    record = _exact(manifest, frozenset({
        "schema", "dataset_id", "raw_root_name", "prepared_relative_root", "raw_files", "prepared_files", "manifest_sha256",
    }), "source manifest")
    if record["schema"] != "autorole.n1.source-manifest.v1":
        raise ValueError("unsupported source manifest schema")
    dataset = _dataset(record["dataset_id"])
    if record["raw_root_name"] != RAW_ROOT_NAMES[dataset] or record["prepared_relative_root"] != PREPARED_ROOTS[dataset]:
        raise ValueError("source root identity changed")
    for key, roster in (("raw_files", _RAW_FILES[dataset]), ("prepared_files", _PREPARED_FILES[dataset])):
        if record[key] != [{"relative_path": path, "sha256": digest} for path, digest in roster]:
            raise ValueError("source file roster or official identity changed")
        for item in record[key]:
            _sha(item["sha256"], f"{key} SHA-256")
    unsigned = {key: record[key] for key in record if key != "manifest_sha256"}
    if record["manifest_sha256"] != canonical_sha256(unsigned):
        raise ValueError("source manifest SHA-256 mismatch")
    return json.loads(json.dumps(record))


def build_split_manifest(
    dataset_id: str,
    spans: Sequence[SplitSpan],
    *,
    missing_evidence: Sequence[str] = (),
) -> dict[str, Any]:
    """Create a declared split, or an explicit NOT_READY record for missing provenance."""

    dataset = _dataset(dataset_id)
    gaps = list(missing_evidence)
    if any(not isinstance(item, str) or not item for item in gaps) or len(set(gaps)) != len(gaps):
        raise ValueError("missing evidence must be unique non-empty names")
    if gaps:
        if spans:
            raise ValueError("NOT_READY split cannot invent spans while evidence is missing")
        record: dict[str, Any] = {
            "schema": "autorole.n1.split-manifest.v1", "dataset_id": dataset,
            "status": "NOT_READY", "missing_evidence": gaps, "spans": [],
        }
    else:
        checked = _validate_spans(spans)
        record = {
            "schema": "autorole.n1.split-manifest.v1", "dataset_id": dataset,
            "status": "READY", "missing_evidence": [],
            "spans": [asdict(item) for item in checked],
        }
    record["manifest_sha256"] = canonical_sha256(record)
    validate_split_manifest(record)
    return record


def _validate_spans(spans: Sequence[SplitSpan]) -> tuple[SplitSpan, ...]:
    if not isinstance(spans, Sequence) or isinstance(spans, (str, bytes)) or not spans:
        raise ValueError("READY split requires non-empty spans")
    rows = tuple(spans)
    if any(not isinstance(item, SplitSpan) for item in rows):
        raise ValueError("split spans must be SplitSpan records")
    seen_groups: set[str] = set()
    seen_resets: set[str] = set()
    previous_stop = 0
    for row in rows:
        if not isinstance(row.group_id, str) or not row.group_id or row.group_id in seen_groups:
            raise ValueError("split group IDs must be non-empty and globally disjoint")
        if row.split not in _SPLITS:
            raise ValueError("split spans must use train, val, or test")
        if not isinstance(row.reset_id, str) or not row.reset_id or row.reset_id in seen_resets:
            raise ValueError("reset IDs must be non-empty and globally disjoint")
        if type(row.start) is not int or row.start < 0:
            raise ValueError("span start must be a non-negative integer")
        start, stop = row.start, _positive_int(row.stop, "span stop")
        if stop <= start:
            raise ValueError("span stop must be after start")
        if start < previous_stop:
            raise ValueError("split spans overlap; a window could cross groups")
        seen_groups.add(row.group_id)
        seen_resets.add(row.reset_id)
        previous_stop = stop
    return rows


def validate_split_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    record = _exact(manifest, frozenset({
        "schema", "dataset_id", "status", "missing_evidence", "spans", "manifest_sha256",
    }), "split manifest")
    if record["schema"] != "autorole.n1.split-manifest.v1":
        raise ValueError("unsupported split manifest schema")
    _dataset(record["dataset_id"])
    if record["status"] not in {"READY", "NOT_READY"}:
        raise ValueError("split status must be READY or NOT_READY")
    if not isinstance(record["missing_evidence"], list) or not isinstance(record["spans"], list):
        raise ValueError("split manifest lists are malformed")
    if (any(not isinstance(item, str) or not item for item in record["missing_evidence"])
            or len(set(record["missing_evidence"])) != len(record["missing_evidence"])):
        raise ValueError("split missing evidence is malformed")
    if record["status"] == "NOT_READY":
        if not record["missing_evidence"] or record["spans"]:
            raise ValueError("NOT_READY must state absence and cannot invent spans")
    else:
        if record["missing_evidence"]:
            raise ValueError("READY split cannot hide missing evidence")
        try:
            _validate_spans(tuple(SplitSpan(**item) for item in record["spans"]))
        except (TypeError, ValueError) as error:
            raise ValueError("split spans are invalid") from error
    _sha(record["manifest_sha256"], "split manifest SHA-256")
    unsigned = {key: record[key] for key in record if key != "manifest_sha256"}
    if record["manifest_sha256"] != canonical_sha256(unsigned):
        raise ValueError("split manifest SHA-256 mismatch")
    return json.loads(json.dumps(record))


def build_static_graph_manifest(
    dataset_id: str,
    *,
    node_ids: Sequence[str],
    seed: int | None = None,
) -> dict[str, Any]:
    """Freeze a policy graph, never a dynamic-neighbor or physical-radio claim."""

    dataset = _dataset(dataset_id)
    nodes = tuple(node_ids)
    if not nodes or len(nodes) != len(set(nodes)) or any(not isinstance(item, str) or not item for item in nodes):
        raise ValueError("node IDs must be unique non-empty strings")
    if dataset == "uci_hydraulic_ps1":
        if nodes != ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6") or seed is not None:
            raise ValueError("UCI graph is the fixed PS1--PS6 virtual policy path")
        edges, semantics, seed_value, coordinate_hash, coordinate_source_hash = [[i, i + 1] for i in range(5)], "static_virtual_policy_graph_not_physical", None, None, None
        graph_parameters = {"mode": "fixed_path", "k": None, "directed": False, "self_loops": False, "radius": None, "distance": None, "neighbor_order": None, "edge_order": "canonical_undirected"}
    elif dataset == "indoor_fire":
        if len(nodes) < 2 or seed != 20260812:
            raise ValueError("Indoor graph requires at least two source-bound nodes and frozen seed 20260812")
        order = np.random.default_rng(seed).permutation(len(nodes)).tolist()
        edges = sorted([sorted((order[index], order[index + 1])) for index in range(len(order) - 1)])
        semantics, seed_value, coordinate_hash, coordinate_source_hash = "seeded_static_virtual_policy_graph_not_physical", seed, None, None
        graph_parameters = {"mode": "seeded_hamiltonian_path", "k": None, "directed": False, "self_loops": False, "radius": None, "distance": None, "neighbor_order": "numpy_pcg64_permutation", "edge_order": "canonical_undirected"}
    else:
        if seed is not None or nodes != INTEL_NODE_IDS:
            raise ValueError("Intel graph requires the exact official 1--54 mote order")
        coordinate_source_hash = _RAW_FILES["intel_lab"][2][1]
        points = _intel_coordinates()
        edges = _intel_nearest_neighbor_edges(points)
        semantics, seed_value = "static_coordinate_derived_policy_graph_not_physical", None
        coordinate_hash = sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
        graph_parameters = dict(INTEL_GRAPH_PARAMETERS)
    record: dict[str, Any] = {
        "schema": "autorole.n1.static-graph-manifest.v1", "dataset_id": dataset,
        "graph_semantics": semantics, "node_ids": list(nodes), "edges": edges,
        "seed": seed_value, "coordinate_sha256": coordinate_hash, "coordinate_source_sha256": coordinate_source_hash, "dynamic_neighbors": False,
        "graph_parameters": graph_parameters,
    }
    record["manifest_sha256"] = canonical_sha256(record)
    validate_static_graph_manifest(record)
    return record


def _intel_nearest_neighbor_edges(points: np.ndarray) -> list[list[int]]:
    edges: list[tuple[int, int]] = []
    exact = points.astype(np.float64)
    for destination in range(len(points)):
        ranked = sorted(
            (float(np.sum(np.square(exact[source] - exact[destination]))), source)
            for source in range(len(points)) if source != destination
        )
        edges.extend((source, destination) for _, source in ranked[:4])
    result = [list(edge) for edge in sorted(edges)]
    if canonical_sha256({"edges": result}) != INTEL_EDGE_ROSTER_SHA256:
        raise ValueError("Intel deterministic edge roster SHA-256 changed")
    return result


def _intel_coordinates() -> np.ndarray:
    points = np.asarray(INTEL_COORDINATES, dtype=np.float32)
    if points.shape != (54, 2) or sha256(points.tobytes()).hexdigest() != INTEL_COORDINATE_ARRAY_SHA256:
        raise ValueError("Intel exact coordinate roster or payload SHA-256 changed")
    return points


def validate_static_graph_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Reject graph-claim drift; coordinates remain external source evidence."""

    record = _exact(manifest, frozenset({
        "schema", "dataset_id", "graph_semantics", "node_ids", "edges", "seed", "coordinate_sha256", "coordinate_source_sha256", "graph_parameters",
        "dynamic_neighbors", "manifest_sha256",
    }), "static graph manifest")
    if record["schema"] != "autorole.n1.static-graph-manifest.v1":
        raise ValueError("unsupported static graph manifest schema")
    dataset = _dataset(record["dataset_id"])
    nodes, edges = record["node_ids"], record["edges"]
    if not isinstance(nodes, list) or not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("static graph node IDs are malformed")
    if not isinstance(edges, list) or any(not isinstance(edge, list) or len(edge) != 2 for edge in edges):
        raise ValueError("static graph edges are malformed")
    if edges != sorted(edges) or any(
        type(index) is not int or index < 0 or index >= len(nodes) or edge[0] == edge[1]
        for edge in edges for index in edge
    ):
        raise ValueError("static graph edges must be canonical simple undirected indices")
    if record["dynamic_neighbors"] is not False:
        raise ValueError("N1 graph cannot claim dynamic neighbors")
    if dataset == "uci_hydraulic_ps1":
        expected_parameters = {"mode": "fixed_path", "k": None, "directed": False, "self_loops": False, "radius": None, "distance": None, "neighbor_order": None, "edge_order": "canonical_undirected"}
        if nodes != ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6"] or edges != [[i, i + 1] for i in range(5)] or record["seed"] is not None or record["coordinate_sha256"] is not None or record["coordinate_source_sha256"] is not None or record["graph_semantics"] != "static_virtual_policy_graph_not_physical" or record["graph_parameters"] != expected_parameters:
            raise ValueError("UCI virtual graph claim changed")
    elif dataset == "indoor_fire":
        expected_parameters = {"mode": "seeded_hamiltonian_path", "k": None, "directed": False, "self_loops": False, "radius": None, "distance": None, "neighbor_order": "numpy_pcg64_permutation", "edge_order": "canonical_undirected"}
        if len(nodes) < 2 or record["seed"] != 20260812 or record["coordinate_sha256"] is not None or record["coordinate_source_sha256"] is not None or record["graph_semantics"] != "seeded_static_virtual_policy_graph_not_physical" or record["graph_parameters"] != expected_parameters:
            raise ValueError("Indoor seeded virtual graph claim changed")
        order = np.random.default_rng(20260812).permutation(len(nodes)).tolist()
        expected = sorted([sorted((order[index], order[index + 1])) for index in range(len(order) - 1)])
        if edges != expected:
            raise ValueError("Indoor seeded virtual graph edges changed")
    else:
        expected_points = _intel_coordinates()
        expected_edges = _intel_nearest_neighbor_edges(expected_points)
        if (
            nodes != list(INTEL_NODE_IDS) or edges != expected_edges or record["seed"] is not None
            or record["graph_semantics"] != "static_coordinate_derived_policy_graph_not_physical"
            or record["coordinate_sha256"] != INTEL_COORDINATE_ARRAY_SHA256
            or record["coordinate_source_sha256"] != _RAW_FILES["intel_lab"][2][1]
            or record["graph_parameters"] != INTEL_GRAPH_PARAMETERS
        ):
            raise ValueError("Intel coordinate-derived policy graph, parameters, order, or tie-break changed")
    _sha(record["manifest_sha256"], "static graph manifest SHA-256")
    unsigned = {key: record[key] for key in record if key != "manifest_sha256"}
    if record["manifest_sha256"] != canonical_sha256(unsigned):
        raise ValueError("static graph manifest SHA-256 mismatch")
    return json.loads(json.dumps(record))


def build_fold_local_q7_normalization_manifest(
    dataset_id: str,
    values: np.ndarray,
    observed_mask: np.ndarray,
    split_manifest: Mapping[str, Any],
    *,
    fold_id: str,
) -> dict[str, Any]:
    """Fit robust Q7-headroom affine statistics on only declared train spans."""

    dataset = _dataset(dataset_id)
    split = validate_split_manifest(split_manifest)
    if split["dataset_id"] != dataset or split["status"] != "READY":
        raise ValueError("normalization requires a READY split for its own dataset, not NOT_READY evidence")
    if not isinstance(fold_id, str) or not fold_id:
        raise ValueError("fold ID must be non-empty")
    array, mask = np.asarray(values), np.asarray(observed_mask)
    input_dim = ANCHOR_INPUT_DIMS[dataset]
    if array.dtype != np.float32 or array.ndim != 3 or array.shape[-1] != input_dim:
        raise ValueError("normalization input dimension and float32 shape must match anchor")
    if mask.shape != array.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError("normalization mask must match values and be binary")
    train_indices = np.concatenate([
        np.arange(item["start"], item["stop"], dtype=np.int64)
        for item in split["spans"] if item["split"] == "train"
    ])
    if not len(train_indices) or int(train_indices.max()) >= len(array):
        raise ValueError("train spans must be non-empty and inside prepared values")
    centers: list[float] = []
    denominators: list[float] = []
    for channel in range(input_dim):
        selected = array[train_indices, :, channel][mask[train_indices, :, channel].astype(bool)]
        if not len(selected) or not np.isfinite(selected).all():
            raise ValueError("each train-only normalization channel needs finite observed values")
        center = float(np.median(selected))
        robust_abs = float(np.percentile(np.abs(selected - center), 99.9))
        centers.append(center)
        denominators.append(max(robust_abs / 0.95, 1e-6))
    record: dict[str, Any] = {
        "schema": "autorole.n1.fold-local-q7-normalization.v1", "dataset_id": dataset,
        "fold_id": fold_id, "fit_split": "train", "input_dim": input_dim,
        "split_manifest_sha256": split["manifest_sha256"], "center": centers,
        "denominator": denominators, "robust_abs_percentile": 99.9, "q7_target_abs": 0.95,
    }
    record["manifest_sha256"] = canonical_sha256(record)
    validate_fold_local_q7_normalization_manifest(record, split_manifest=split)
    return record


def validate_fold_local_q7_normalization_manifest(
    manifest: Mapping[str, Any], *, split_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    record = _exact(manifest, frozenset({
        "schema", "dataset_id", "fold_id", "fit_split", "input_dim", "split_manifest_sha256",
        "center", "denominator", "robust_abs_percentile", "q7_target_abs", "manifest_sha256",
    }), "normalization manifest")
    dataset = _dataset(record["dataset_id"])
    split = validate_split_manifest(split_manifest)
    if split["status"] != "READY" or record["fit_split"] != "train":
        raise ValueError("normalization statistics must be fit only on train evidence")
    if record["input_dim"] != ANCHOR_INPUT_DIMS[dataset] or type(record["input_dim"]) is not int:
        raise ValueError("normalization input dimension differs from N1 roster")
    if record["split_manifest_sha256"] != split["manifest_sha256"]:
        raise ValueError("normalization split manifest binding changed")
    if not isinstance(record["fold_id"], str) or not record["fold_id"]:
        raise ValueError("normalization fold ID is invalid")
    for key in ("center", "denominator"):
        if not isinstance(record[key], list) or len(record[key]) != record["input_dim"] or not all(type(x) in {int, float} and np.isfinite(x) for x in record[key]):
            raise ValueError("normalization statistics are malformed")
    if any(value <= 0 for value in record["denominator"]) or record["robust_abs_percentile"] != 99.9 or record["q7_target_abs"] != 0.95:
        raise ValueError("normalization Q7 specification changed")
    _sha(record["manifest_sha256"], "normalization manifest SHA-256")
    unsigned = {key: record[key] for key in record if key != "manifest_sha256"}
    if record["manifest_sha256"] != canonical_sha256(unsigned):
        raise ValueError("normalization manifest SHA-256 mismatch")
    return json.loads(json.dumps(record))


def validate_anchor_manifest_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Validate immutable source/split/graph/normalization joins for one anchor."""

    item = _exact(bundle, frozenset({"source_manifest", "split_manifest", "graph_manifest", "normalization_manifest"}), "anchor manifest bundle")
    source = validate_source_manifest(item["source_manifest"])
    split = validate_split_manifest(item["split_manifest"])
    graph = validate_static_graph_manifest(item["graph_manifest"])
    normalization = validate_fold_local_q7_normalization_manifest(item["normalization_manifest"], split_manifest=split)
    if source["dataset_id"] != split["dataset_id"] or source["dataset_id"] != normalization["dataset_id"]:
        raise ValueError("bundle dataset identity mismatch")
    if graph["dataset_id"] != source["dataset_id"]:
        raise ValueError("bundle graph is missing, substituted, or dynamic")
    if source["dataset_id"] == "intel_lab" and graph["coordinate_source_sha256"] != source["raw_files"][2]["sha256"]:
        raise ValueError("bundle graph coordinate binding changed")
    frozen = {key: item[key] for key in item}
    return {**json.loads(json.dumps(frozen)), "bundle_sha256": canonical_sha256(frozen)}


__all__ = [
    "ANCHOR_INPUT_DIMS", "SplitSpan", "build_fold_local_q7_normalization_manifest",
    "build_source_manifest", "build_split_manifest", "build_static_graph_manifest", "canonical_sha256", "sha256_file",
    "validate_anchor_manifest_bundle", "validate_fold_local_q7_normalization_manifest", "validate_static_graph_manifest",
    "validate_source_manifest", "validate_split_manifest",
]
