#!/usr/bin/env python3
"""Bounded qualification of the first 288 rows of the pinned METR-LA HDF5 file."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import audit_sensorscope_metadata as resource_caps  # noqa: E402
from autorole.data.pems_hdf import (  # noqa: E402
    QualificationError,
    guard_decode_footprint,
    inspect_metadata,
    qualify_prefix,
)
from autorole.utils.provenance import (  # noqa: E402
    committed_bytes,
    file_evidence,
    repository_state,
    strict_json_object,
    verify_file_evidence,
    write_exclusive_json,
)


SCHEMA = "autorole.pems-trace-result.v1"
ASSEMBLY_SCHEMA = "autorole.pems-opaque-assembly.v1"
REVIEW = ROOT / "outputs/p1r_activity/pems_metadata_qualification_v1/review/result.json"
V3_RESULT = ROOT / "outputs/p1r_activity/pems_metadata_qualification_v1/explicit_v3/result.json"
ID_LIST = ROOT / "outputs/p1r_activity/pems_metadata_qualification_v1/explicit_v3/source/graph_sensor_ids.txt"
REVIEW_SHA256 = "994d1ae15fba123b597a7a5d4c8e1cc4a312ba726eb3ab7ed00567c6e43bd8eb"
ID_LIST_SHA256 = "3ba026caa2e6263ab0ea54b0fa1b125dbfa7216544cd05313b555e826292b990"
SOURCE_BYTES = 57_038_056
AUTHOR_FILE_ID = "1pAGRfzMx6K9WWsfDcD1NMbIif0T0saFC"
ROWS = 288


class TraceQualificationError(ValueError):
    """A pin or bounded-prefix condition failed; no broader decode is permitted."""


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _strict_ids(raw: bytes) -> list[str]:
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as error:
        raise TraceQualificationError("frozen station list is not ASCII") from error
    tokens = re.split(r"[\s,]+", text.strip())
    if not text.strip() or any(not re.fullmatch(r"0|[1-9][0-9]*", token or "") for token in tokens):
        raise TraceQualificationError("frozen station list is not strict comma/whitespace decimal IDs")
    if len(tokens) != 207 or len(set(tokens)) != 207:
        raise TraceQualificationError("frozen station list must contain exactly 207 unique IDs")
    return tokens


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TraceQualificationError(message)


def _load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(path, ROOT, head)
    script_raw = committed_bytes(Path(__file__), ROOT, head)
    reader_raw = committed_bytes(ROOT / "src/autorole/data/pems_hdf.py", ROOT, head)
    provenance_raw = committed_bytes(ROOT / "src/autorole/utils/provenance.py", ROOT, head)
    helper_raw = committed_bytes(ROOT / "scripts/data/audit_sensorscope_metadata.py", ROOT, head)
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or config.get("schema") != "autorole.pems-trace-qualification.v1":
        raise TraceQualificationError("expected pinned PeMS trace qualification config")
    author, reader, exposure, caps = (config.get(key) for key in ("author", "reader", "exposure", "resources"))
    _require(isinstance(author, dict) and isinstance(reader, dict) and isinstance(exposure, dict) and isinstance(caps, dict), "config lacks required sections")
    _require(author.get("file_id") == AUTHOR_FILE_ID and author.get("metadata_bytes") == SOURCE_BYTES, "config source identity differs")
    _require(reader.get("library") == "h5py" and reader.get("version") == "3.16.0", "config reader differs")
    _require(exposure.get("qualification_rows") == [0, ROWS], "config does not pin first 288 rows")
    _require((caps.get("stage_seconds"), caps.get("virtual_memory_mib"), caps.get("numeric_threads"), caps.get("nice"), caps.get("io"), caps.get("maximum_derived_output_bytes_per_stage")) == (25, 1024, 1, 19, "idle", 8 << 20), "config resource caps differ")
    return config, {
        "commit": head, "git_status": dirty.splitlines(), "argv": sys.argv,
        "config": str(path.resolve().relative_to(ROOT)), "config_sha256": _sha256(raw),
        "module_sha256": {
            "scripts/data/qualify_pems_trace.py": _sha256(script_raw),
            "src/autorole/data/pems_hdf.py": _sha256(reader_raw),
            "src/autorole/utils/provenance.py": _sha256(provenance_raw),
            "scripts/data/audit_sensorscope_metadata.py": _sha256(helper_raw),
        },
    }


def _bind_review_and_roster() -> tuple[list[str], list[dict[str, object]]]:
    review = strict_json_object(REVIEW.read_bytes(), str(REVIEW))
    _require(_sha256(REVIEW.read_bytes()) == REVIEW_SHA256 and review.get("complete") is True, "parent review pin failed")
    bindings = review.get("input_bindings")
    _require(isinstance(bindings, list), "parent review has no input bindings")
    verified = []
    v3_seen = False
    for item in bindings:
        verified.append(file_evidence(verify_file_evidence(item), purpose="verified_parent_review_input"))
        if Path(str(item.get("path", ""))).resolve() == V3_RESULT.resolve():
            v3_seen = True
    _require(v3_seen, "parent review does not bind explicit v3 result")
    v3 = strict_json_object(V3_RESULT.read_bytes(), str(V3_RESULT))
    _require(v3.get("complete") is True, "explicit v3 result is incomplete")
    artifacts = v3.get("output_artifacts")
    _require(isinstance(artifacts, list), "explicit v3 lacks output artifacts")
    id_seen = False
    for item in artifacts:
        artifact = verify_file_evidence(item)
        verified.append(file_evidence(artifact, purpose="verified_explicit_v3_artifact"))
        if artifact.resolve() == ID_LIST.resolve():
            id_seen = _sha256(artifact.read_bytes()) == ID_LIST_SHA256
    _require(id_seen, "explicit v3 station ID artifact pin failed")
    return _strict_ids(ID_LIST.read_bytes()), verified


def _bind_opaque_source(source: Path, acquisition: Path) -> dict[str, object]:
    manifest = strict_json_object(acquisition.read_bytes(), str(acquisition))
    _require(manifest.get("schema") == ASSEMBLY_SCHEMA and manifest.get("complete") is True, "opaque assembly is incomplete")
    _require(manifest.get("author_file_id") == AUTHOR_FILE_ID and manifest.get("source_bytes") == SOURCE_BYTES, "opaque assembly source identity differs")
    evidence = manifest.get("opaque_source_input")
    actual = verify_file_evidence(evidence)
    _require(actual.resolve() == source.resolve() and actual.stat().st_size == SOURCE_BYTES, "source path or size differs from assembly evidence")
    return file_evidence(actual, purpose="opaque_METR_LA_source_verified_by_assembly")


def _exclusive_npz(path: Path, values: Any, index: Any, station_ids: Any) -> None:
    import numpy as np
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, values=values, index=index, station_ids=station_ids)
            stream.flush(); os.fsync(stream.fileno())
    except BaseException:
        raise


def qualify(config_path: Path, source: Path, acquisition: Path, output: Path) -> dict[str, object]:
    """Write an append-only result and, only after all gates, a 288-row NPZ prefix."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    output.mkdir(parents=True)
    started = time.monotonic()
    report: dict[str, object] = {"schema": SCHEMA, "complete": False, "value_decode_attempted": False,
                                 "authorized_exposure_rows": [0, ROWS], "input_bindings": [], "output_artifacts": []}
    prefix = output / "prefix.npz"
    try:
        config, provenance = _load_config(config_path)
        report["provenance"] = provenance
        report["resource_caps"] = config["resources"]
        resource_caps.establish_resources()
        report["resources"] = resource_caps.resource_gate()
        import h5py
        _require(h5py.__version__ == "3.16.0", "h5py version differs from pinned reader")
        report["h5py_version"] = h5py.__version__
        expected_ids, inherited = _bind_review_and_roster()
        report["input_bindings"] = inherited
        report["input_bindings"].append(file_evidence(config_path, purpose="pinned_trace_qualification_config"))
        report["input_bindings"].append(file_evidence(REVIEW, purpose="pinned_parent_review"))
        report["input_bindings"].append(file_evidence(ID_LIST, purpose="pinned_LA_207_station_ids"))
        report["input_bindings"].append(_bind_opaque_source(source, acquisition))
        report["input_bindings"].append(file_evidence(acquisition, purpose="opaque_assembly_manifest"))
        metadata = inspect_metadata(source, expected_ids)
        layout = metadata["datasets"]["block0_values"]
        guard_decode_footprint(tuple(layout["shape"]), None if layout["chunks"] is None else tuple(layout["chunks"]), 0, ROWS)
        report["value_decode_attempted"] = True
        metadata, values, index, station_ids = qualify_prefix(source, expected_ids, rows=ROWS)
        _require(values.shape == (ROWS, 207) and index.shape == (ROWS,) and station_ids.shape == (207,), "reader returned an unexpected prefix shape")
        _exclusive_npz(prefix, values, index, station_ids)
        report.update(complete=True, metadata=metadata,
                      scope="safe schema and first-prefix diagnostics only; source units unspecified, timezone undeclared; not native observed sensing, causal role, int8, energy, or radio evidence",
                      eligibility_nonempty_descriptive=bool(metadata["missingness"]["global"]["finite_nonzero"]),
                      input_bindings=report["input_bindings"],
                      output_artifacts=[file_evidence(prefix, purpose="authorized_first288_raw_prefix")])
    except Exception as error:
        report["output_artifacts"] = [file_evidence(prefix, purpose="retained_failed_prefix_artifact")] if prefix.exists() else []
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    report["elapsed_seconds"] = time.monotonic() - started
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    total = sum(item["size_bytes"] for item in report["output_artifacts"] if isinstance(item, dict)) + len(json.dumps(report, sort_keys=True, allow_nan=False).encode())
    if total > 8 << 20:
        report.update(complete=False, terminal_error="OutputBudgetExceeded")
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded")
    write_exclusive_json(output / "result.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = qualify(args.config, args.source, args.acquisition, args.output)
    print(json.dumps({key: report.get(key) for key in ("complete", "terminal_error", "value_decode_attempted")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
