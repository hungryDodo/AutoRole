#!/usr/bin/env python3
"""Independently replay an approved PeMS HDF prefix from its contiguous bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
import audit_sensorscope_metadata as audit_resources  # noqa: E402

SCHEMA = "autorole.pems-trace-result.v1"
ASSEMBLY_SCHEMA = "autorole.pems-opaque-assembly.v1"
CONFIG_COMMIT = "53fe3401"
AUTHOR_FILE_ID = "1pAGRfzMx6K9WWsfDcD1NMbIif0T0saFC"
SOURCE_BYTES = 57_038_056
ROWS, STATIONS, STEP = 288, 207, 300_000_000_000
ROSTER = ROOT / "outputs/p1r_activity/pems_metadata_qualification_v1/explicit_v3/source/graph_sensor_ids.txt"
ROSTER_SHA256 = "3ba026caa2e6263ab0ea54b0fa1b125dbfa7216544cd05313b555e826292b990"
RESOURCE_HELPER = ROOT / "scripts/data/audit_sensorscope_metadata.py"


class PrefixReplayError(RuntimeError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PrefixReplayError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _evidence(path: Path, purpose: str) -> dict[str, object]:
    _require(path.is_file(), f"required file is absent: {path}")
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size,
            "sha256": _sha256(path), "purpose": purpose}


def _provenance(config: Path) -> dict[str, object]:
    """Record the executable and helper independently of the primary reader."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.splitlines()
    modules = {"scripts/data/replay_pems_trace.py": _sha256(Path(__file__)),
               "scripts/data/audit_sensorscope_metadata.py": _sha256(RESOURCE_HELPER)}
    for path, digest in modules.items():
        raw = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
        _require(hashlib.sha256(raw).hexdigest() == digest, f"uncommitted verifier: {path}")
    return {"commit": commit, "git_status": status, "argv": sys.argv,
            "config": str(config.resolve().relative_to(ROOT)),
            "config_sha256": _sha256(config), "module_sha256": modules}


def _verify(item: dict[str, object]) -> Path:
    path = Path(str(item["path"]))
    _require(path.is_file() and path.stat().st_size == item["size_bytes"] and _sha256(path) == item["sha256"],
             f"input evidence differs: {path}")
    return path


def _production(directory: Path) -> dict[str, Any]:
    result = _strict_json(directory / "result.json")
    _require(result.get("schema") == SCHEMA and result.get("complete") is True and
             result.get("authorized_exposure_rows") == [0, ROWS], "production identity or scope differs")
    provenance = result["provenance"]
    required = {"scripts/data/qualify_pems_trace.py", "src/autorole/data/pems_hdf.py",
                "src/autorole/utils/provenance.py", "scripts/data/audit_sensorscope_metadata.py"}
    _require(set(provenance["module_sha256"]) == required, "production module inventory differs")
    for path, digest in provenance["module_sha256"].items():
        raw = subprocess.check_output(["git", "show", f"{provenance['commit']}:{path}"], cwd=ROOT)
        _require(hashlib.sha256(raw).hexdigest() == digest, "production committed source differs")
    for item in result["input_bindings"] + result["output_artifacts"]:
        _verify(item)
    return result


def _strict_json(path: Path) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in items:
            if key in output: raise PrefixReplayError(f"duplicate JSON key: {key}")
            output[key] = value
        return output
    try:
        result = json.loads(path.read_bytes(), object_pairs_hook=pairs,
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PrefixReplayError(f"invalid assembly manifest: {error}") from error
    _require(isinstance(result, dict), "assembly manifest is not a JSON object")
    return result


def _config(path: Path) -> dict[str, object]:
    relative = path.resolve().relative_to(ROOT).as_posix()
    frozen = subprocess.run(["git", "show", f"{CONFIG_COMMIT}:{relative}"], cwd=ROOT,
                            capture_output=True, check=False).stdout
    actual = path.read_bytes()
    _require(frozen and frozen == actual, "config differs from frozen commit 53fe3401")
    text = actual.decode("utf-8")
    for required in ("schema: autorole.pems-trace-qualification.v1", "qualification_rows: [0, 288]",
                     "raw_index_nominal_step: 300000000000", "stage_seconds: 25", "virtual_memory_mib: 1024",
                     "numeric_threads: 1", "nice: 19", "io: idle"):
        _require(required in text, f"frozen config lacks {required}")
    return _evidence(path, "frozen_pems_trace_qualification_config")


def _source(source: Path, acquisition: Path) -> tuple[dict[str, object], dict[str, object]]:
    manifest = _strict_json(acquisition)
    _require(manifest.get("schema") == ASSEMBLY_SCHEMA and manifest.get("complete") is True,
             "assembly manifest is incomplete or wrong schema")
    _require(manifest.get("author_file_id") == AUTHOR_FILE_ID and manifest.get("source_bytes") == SOURCE_BYTES,
             "assembly source identity differs")
    evidence = manifest.get("opaque_source_input")
    _require(isinstance(evidence, dict) and Path(str(evidence.get("path", ""))).resolve() == source.resolve(),
             "source path differs from assembly evidence")
    _require(source.is_file() and source.stat().st_size == SOURCE_BYTES and evidence.get("size_bytes") == SOURCE_BYTES,
             "source size differs")
    _require(isinstance(evidence.get("sha256"), str) and _sha256(source) == evidence["sha256"], "source SHA-256 differs")
    return _evidence(source, "opaque_METR_LA_source_verified_by_assembly"), _evidence(acquisition, "opaque_assembly_manifest")


def _roster() -> list[str]:
    _require(ROSTER.is_file() and _sha256(ROSTER) == ROSTER_SHA256, "author roster pin failed")
    tokens = re.split(r"[\s,]+", ROSTER.read_text(encoding="ascii").strip())
    _require(len(tokens) == STATIONS and len(set(tokens)) == STATIONS and
             all(re.fullmatch(r"0|[1-9][0-9]*", token or "") for token in tokens), "author roster is invalid")
    return tokens


def _hard_dataset(group: Any, name: str, h5py: Any) -> Any:
    _require(isinstance(group.get(name, getlink=True), h5py.HardLink), f"df/{name} is not a hard link")
    data = group[name]
    _require(isinstance(data, h5py.Dataset), f"df/{name} is not a dataset")
    plist = data.id.get_create_plist()
    _require(not data.is_virtual and plist.get_external_count() == 0, f"df/{name} is virtual or external")
    _require(plist.get_nfilters() == 0, f"df/{name} has filters")
    return data


def _station_id(value: Any) -> str:
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool): return str(int(value))
    if isinstance(value, (bytes, np.bytes_)): return bytes(value).decode("ascii").rstrip("\0")
    if isinstance(value, str): value.encode("ascii"); return value.rstrip("\0")
    raise PrefixReplayError("station ID is not fixed-width integer or ASCII")


def _station_axis(data: Any, label: str) -> list[str]:
    _require(data.ndim == 1 and data.dtype.kind in {"i", "u", "S", "U"} and data.dtype.kind != "O",
             f"{label} is not a fixed-width station axis")
    return [_station_id(value) for value in data[...]]


def _layout(data: Any) -> dict[str, object]:
    return {"dtype": data.dtype.str, "shape": [int(value) for value in data.shape],
            "chunks": None if data.chunks is None else [int(value) for value in data.chunks], "filters": []}


def _read_raw(path: Path, offset: int, count: int) -> bytes:
    _require(isinstance(offset, int) and offset >= 0 and count >= 0, "invalid raw extent")
    with path.open("rb", buffering=0) as stream:
        stream.seek(offset); raw = stream.read(count)
    _require(len(raw) == count, "raw extent is truncated")
    return raw


def _float_format(dtype: np.dtype[Any]) -> str:
    _require(dtype.kind == "f" and dtype.itemsize in (4, 8) and dtype.str[0] in ("<", ">"),
             "block0_values must be explicit-endian float32 or float64")
    return dtype.str[0] + ("f" if dtype.itemsize == 4 else "d")


def _counts(raw: bytes, fmt: str, ids: list[str]) -> dict[str, object]:
    keys = ("total", "nan", "posinf", "neginf", "finite", "zero", "finite_nonzero", "finite_negative")
    whole = dict.fromkeys(keys, 0); stations = [dict.fromkeys(keys, 0) for _ in ids]
    for position, (value,) in enumerate(struct.iter_unpack(fmt, raw)):
        for target in (whole, stations[position % STATIONS]):
            target["total"] += 1
            if math.isnan(value): target["nan"] += 1
            elif math.isinf(value): target["posinf" if value > 0 else "neginf"] += 1
            else:
                target["finite"] += 1
                if value == 0: target["zero"] += 1
                else: target["finite_nonzero"] += 1
                if value < 0: target["finite_negative"] += 1
    return {"global": whole, "per_station": dict(zip(ids, stations)),
            "mask_definition": "finite_nonzero; benchmark eligibility only, not an observed-sensing mask"}


def _index(source: Path, data: Any, rows: int) -> tuple[dict[str, object], list[int]]:
    dtype = data.dtype
    _require(data.ndim == 1 and data.shape == (rows,) and data.chunks is None and dtype.kind == "i" and
             dtype.itemsize == 8 and dtype.str[0] in ("<", ">"), "axis1 must be contiguous explicit-endian int64")
    offset = data.id.get_offset()
    _require(isinstance(offset, int) and offset >= 0 and data.id.get_storage_size() == rows * 8,
             "axis1 has no complete contiguous raw storage")
    values = [value[0] for value in struct.iter_unpack(dtype.str[0] + "q", _read_raw(source, offset, rows * 8))]
    differences = [later - earlier for earlier, later in zip(values, values[1:])]
    return {"dtype": dtype.str, "first_raw_int": values[0] if values else None, "last_raw_int": values[-1] if values else None,
            "duplicate_count": sum(value == 0 for value in differences),
            "nonpositive_increment_count": sum(value <= 0 for value in differences),
            "increments_not_300000000000_count": sum(value != STEP for value in differences), "timezone": "undeclared"}, values


def _npz(path: Path, values: np.ndarray, index: np.ndarray, station_ids: np.ndarray) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"): flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, values=values, index=index, station_ids=station_ids)
            stream.flush(); os.fsync(stream.fileno())
    except BaseException:
        raise


def replay(config: Path, source: Path, acquisition: Path, production: Path, output: Path) -> dict[str, object]:
    if output.exists() or output.is_symlink(): raise FileExistsError(f"output exists: {output}")
    _require(production.is_dir() and output.resolve().parent == production.resolve(), "output must be a new direct production child")
    output.mkdir(); prefix = output / "prefix.npz"; started = time.monotonic()
    report: dict[str, object] = {"schema": SCHEMA, "complete": False, "value_decode_attempted": False,
                                 "authorized_exposure_rows": [0, ROWS], "input_bindings": [], "output_artifacts": [],
                                 "resource_caps": {"stage_seconds": 25, "virtual_memory_mib": 1024,
                                                   "numeric_threads": 1, "nice": 19, "io": "idle",
                                                   "maximum_derived_output_bytes_per_stage": 8 << 20}}
    try:
        report["provenance"] = _provenance(config)
        audit_resources.establish_resources(); report["resources"] = audit_resources.resource_gate()
        config_binding = _config(config); source_binding, acquisition_binding = _source(source, acquisition); author_ids = _roster()
        primary = _production(production)
        _require(primary["provenance"]["config_sha256"] == config_binding["sha256"], "production config differs")
        import h5py
        _require(h5py.__version__ == "3.16.0", "h5py version differs from pinned 3.16.0")
        report["h5py_version"] = h5py.__version__
        with h5py.File(source, "r") as handle:
            _require(list(handle.keys()) == ["df"] and isinstance(handle.get("df", getlink=True), h5py.HardLink), "HDF root differs")
            group = handle["df"]; required = {"axis0", "axis1", "block0_items", "block0_values"}
            _require(isinstance(group, h5py.Group) and set(group.keys()) == required, "df dataset set differs")
            axis0, axis1, items, value_data = (_hard_dataset(group, name, h5py) for name in ("axis0", "axis1", "block0_items", "block0_values"))
            station_ids, item_ids = _station_axis(axis0, "axis0"), _station_axis(items, "block0_items")
            _require(station_ids == item_ids and len(station_ids) == STATIONS and len(set(station_ids)) == STATIONS, "station axes differ")
            _require(set(station_ids) == set(author_ids), "station IDs fail author roster bijection")
            rows, columns = value_data.shape
            _require(value_data.ndim == 2 and rows >= ROWS and columns == STATIONS and value_data.chunks is None, "value layout cannot replay prefix")
            fmt = _float_format(value_data.dtype); offset = value_data.id.get_offset(); item_bytes = value_data.dtype.itemsize
            _require(isinstance(offset, int) and offset >= 0 and value_data.id.get_storage_size() == rows * columns * item_bytes,
                     "value dataset has no complete contiguous raw storage")
            raw = _read_raw(source, offset, ROWS * STATIONS * item_bytes)
            index_metadata, raw_index = _index(source, axis1, int(rows))
            value_dtype, index_dtype = value_data.dtype, axis1.dtype
            layouts = {"axis0": _layout(axis0), "axis1": _layout(axis1), "block0_items": _layout(items), "block0_values": _layout(value_data)}
        report["value_decode_attempted"] = True
        values = np.frombuffer(raw, dtype=value_dtype).reshape(ROWS, STATIONS).copy()
        index = np.asarray(raw_index[:ROWS], dtype=index_dtype); ids = np.asarray(station_ids)
        _npz(prefix, values, index, ids)
        with np.load(prefix, allow_pickle=False) as saved:
            output_values = saved["values"]
            _require(output_values.shape == values.shape and output_values.dtype.kind == values.dtype.kind and
                     output_values.dtype.itemsize == values.dtype.itemsize and
                     np.array_equal(saved["index"], index) and np.array_equal(saved["station_ids"], ids), "NPZ fields differ")
            if output_values.dtype.str[0] == value_dtype.str[0]:
                _require(output_values.tobytes(order="C") == raw, "NPZ values differ bit-exactly from raw prefix bytes")
            else:
                _require(all(struct.pack(fmt, float(left)) == struct.pack(fmt, float(right))
                             for left, right in zip(values.flat, output_values.flat)),
                         "NPZ values differ under explicit numeric encoding")
        counts = _counts(raw, fmt, station_ids)
        expected = primary["metadata"]
        for key, value in {"rows": int(rows), "stations": STATIONS, "station_ids_hdf_order": station_ids,
                           "expected_to_hdf_permutation": [station_ids.index(value) for value in author_ids],
                           "index": index_metadata, "prefix_rows": ROWS, "source_units": "unspecified"}.items():
            _require(expected[key] == value, f"production metadata differs: {key}")
        for name, layout in layouts.items():
            for key, value in layout.items():
                _require(expected["datasets"][name][key] == value, f"production layout differs: {name}.{key}")
        for key in ("global", "per_station"):
            _require(expected["missingness"][key] == counts[key], f"production scalar counts differ: {key}")
        with np.load(production / "prefix.npz", allow_pickle=False) as original:
            _require(set(original.files) == {"values", "index", "station_ids"}, "production NPZ keys differ")
            _require(original["values"].dtype.str == value_dtype.str and original["values"].shape == values.shape and
                     original["values"].tobytes(order="C") == raw and np.array_equal(original["index"], index) and
                     np.array_equal(original["station_ids"], ids), "production prefix differs from independent bytes")
        report.update(complete=True, metadata={"format": "pems_author_hdf_v1", "datasets": layouts, "rows": int(rows), "stations": STATIONS,
                      "station_ids_hdf_order": station_ids, "expected_to_hdf_permutation": [station_ids.index(value) for value in author_ids],
                      "index": index_metadata, "prefix_rows": ROWS, "missingness": counts, "source_units": "unspecified"},
                      production_prefix_bits_exact=True, independent_scalar_counts_exact=True,
                      global_index_exact=True, station_binding_exact=True, all_required_proofs_complete=True,
                      proof_limit="HDF offsets/layout still use h5py metadata; raw prefix bytes and scalar arithmetic are separate implementations",
                      scope="independent raw prefix numeric presence only; no native clock, observed-mask, density, quality, role, physical, radio, energy, or int8 claim",
                      input_bindings=[config_binding, source_binding, acquisition_binding, _evidence(ROSTER, "frozen_author_207_station_roster"),
                                      _evidence(RESOURCE_HELPER, "resource_caps_helper")],
                      output_artifacts=[_evidence(prefix, "independent_authorized_first288_raw_prefix")])
        report["input_bindings"].extend([_evidence(production / "result.json", "production prefix diagnostics"),
                                         _evidence(production / "prefix.npz", "production authorized prefix")])
    except Exception as error:
        report["output_artifacts"] = ([_evidence(prefix, "retained_failed_independent_prefix_artifact")]
                                      if prefix.is_file() else [])
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    report["elapsed_seconds"] = time.monotonic() - started; report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded")
    if len(json.dumps(report).encode()) + sum(item["size_bytes"] for item in report["output_artifacts"]) > 8 << 20:
        report.update(complete=False, terminal_error="OutputBudgetExceeded")
    with os.fdopen(os.open(output / "result.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False); stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", required=True, type=Path); parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--acquisition", required=True, type=Path); parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(); report = replay(args.config, args.source, args.acquisition, args.production, args.output)
    print(json.dumps({key: report.get(key) for key in ("complete", "terminal_error", "value_decode_attempted")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
