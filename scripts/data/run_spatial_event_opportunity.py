#!/usr/bin/env python3
"""Run the bounded native-coordinate moving-event opportunity pilot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT_ROOT = ROOT / "outputs/p1r_spatial"


def _repository_state() -> tuple[str, tuple[str, ...]]:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tuple(subprocess.check_output(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=ROOT, text=True,
        ).splitlines()),
    )


LAUNCH_STATE = _repository_state()
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402
from autorole.data.freiburg_weather import (  # noqa: E402
    DATA_NAME as FREIBURG_DATA_NAME,
    METADATA_NAME as FREIBURG_METADATA_NAME,
    freiburg_weather_root,
    load_freiburg_weather_dataset,
)
from autorole.data.intel import intel_root, load_intel_dataset  # noqa: E402
from autorole.data.paths import resolve_data_root  # noqa: E402
from autorole.data.spatial_event_opportunity import run_spatial_event_opportunity  # noqa: E402
from autorole.data.spatial_event_task import prepare_spatial_source  # noqa: E402


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _committed_bytes(path: Path) -> bytes:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError as error:
        raise ValueError("spatial event config must be inside the repository") from error
    raw = resolved.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{LAUNCH_STATE[0]}:{relative.as_posix()}"], cwd=ROOT,
    )
    if raw != committed:
        raise RuntimeError("spatial event config differs from the launch commit")
    return raw


def _file_spec(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("spatial source file identity must be a mapping")
    result = dict(value)
    digest = result.get("sha256")
    size = result.get("bytes")
    if (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size <= 0
    ):
        raise ValueError("spatial source file identity is invalid")
    return result


def validate_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    required_mappings = (
        "sources", "split", "preprocessing", "event_process", "density",
        "information_cut", "bid_protocol", "arms", "metric", "work", "native_change_diagnostic",
        "gate", "boundaries",
    )
    if (
        config.get("schema") != "autorole.spatial-event-opportunity-pilot.v2"
        or config.get("task_id") != "native-coordinate-moving-gaussian-rich-sensing-v1"
        or any(not isinstance(config.get(name), Mapping) for name in required_mappings)
        or set(config["sources"]) != {"intel_lab", "freiburg_weather"}
    ):
        raise ValueError("spatial event schema, task or section roster changed")
    sources = config["sources"]
    expected_channels = {"intel_lab": "temperature", "freiburg_weather": "Ta_deg_C"}
    expected_files = {
        "intel_lab": {"data_txt", "mote_locs_txt", "connectivity_txt"},
        "freiburg_weather": {"data_csv", "metadata_csv"},
    }
    for source, channel in expected_channels.items():
        row = sources[source]
        if row.get("channel") != channel or set(row.get("files", {})) != expected_files[source]:
            raise ValueError("spatial event source identity changed")
        for file_row in row["files"].values():
            _file_spec(file_row)
    split = config["split"]
    if split != {
        "calibration": "train_only", "evaluation": "validation_only",
        "test_partition_used": False, "first_validation_step_is_reset_only": True,
    }:
        raise ValueError("spatial event split boundary changed")
    preprocessing = config["preprocessing"]
    positive = (
        "minimum_scale", "train_fit_value_outlier_abs_z", "evaluation_innovation_clip_abs_z",
    )
    if (
        any(float(preprocessing.get(name, 0.0)) <= 0.0 for name in positive)
        or int(preprocessing.get("minimum_train_clean_innovation_pairs_per_node", 0)) < 32
        or preprocessing.get("node_center") != "train_median"
        or preprocessing.get("innovation_center") != "train_median"
        or preprocessing.get("no_imputation_as_truth") is not True
    ):
        raise ValueError("spatial event preprocessing changed")
    event = config["event_process"]
    fit_seeds = tuple(int(value) for value in event.get("fit_seeds", ()))
    validation_seeds = tuple(int(value) for value in event.get("validation_seeds", ()))
    seeds = fit_seeds + validation_seeds + tuple(int(event.get(name, 0)) for name in (
        "background_resample_seed", "wrong_coordinate_seed",
    ))
    if (
        event.get("spatial_kernel") != "gaussian_rbf_on_native_xy"
        or tuple(float(v) for v in event.get("peak_amplitudes_in_train_innovation_sigma", ()))
        != (4.0, 6.0)
        or (int(event.get("duration_steps", 0)), int(event.get("period_steps", 0)),
            int(event.get("first_start_step", 0))) != (16, 64, 16)
        or float(event.get("motion_speed_sigma_per_step", -1.0)) != 0.125
        or len(fit_seeds) != 3
        or len(validation_seeds) != 5
        or len(set(seeds)) != len(seeds)
        or min(seeds) <= 0
    ):
        raise ValueError("spatial event process changed")
    density = config["density"]
    if (
        tuple(density.get("rosters", ())) != ("native_full", "geometry_farthest_half")
        or density.get("event_trajectory_shared_before_density_subsetting") is not True
    ):
        raise ValueError("spatial density intervention changed")
    budgets = config.get("budgets")
    if not isinstance(budgets, list) or budgets != [
        {"id": "fixed_k_4", "kind": "fixed_k", "value": 4},
        {"id": "fixed_fraction_20pct", "kind": "fixed_fraction", "value": 0.20},
    ]:
        raise ValueError("spatial event budgets changed")
    cut = config["information_cut"]
    if (
        cut.get("decision") != "choose rich reporters for target step t_plus_1"
        or cut.get("legal_local_input") != "own_available_clipped_innovation_at_t"
        or set(cut.get("forbidden", ()))
        != {"target_step_signal", "future_background", "test_values", "hidden_missingness_outcome"}
    ):
        raise ValueError("spatial event information cut changed")
    if config["bid_protocol"] != {
        "payload_bytes": 1,
        "score": "absolute_clipped_local_innovation_plus_event",
        "finite_code_range": [0, 254],
        "unavailable_code": 255,
        "decoded_score_range": [0.0, 10.0],
        "maximum_score_derivation": "evaluation_background_clip_4_plus_maximum_event_peak_6",
    }:
        raise ValueError("spatial event one-byte bid protocol changed")
    gate = config["gate"]
    expected_gate = {
        "minimum_oracle_gain_vs_whole_reference": 0.15,
        "minimum_legal_gain_vs_whole_reference": 0.10,
        "minimum_legal_case_fraction": 0.75,
        "minimum_tracker_gain_over_wrong_coordinates_for_spatial_claim": 0.05,
    }
    if (
        any(float(gate.get(name, -1.0)) != expected for name, expected in expected_gate.items())
        or gate.get("require_positive_legal_gain_both_backgrounds") is not True
        or gate.get("require_both_sources_or_explicit_source_rejection") is not True
        or gate.get("require_tracker_meets_legal_gain_gate_for_spatial_claim") is not True
    ):
        raise ValueError("spatial event gate changed")
    boundaries = config["boundaries"]
    if (
        boundaries.get("development_only") is not True
        or boundaries.get("synthetic_event_truth") is not True
        or boundaries.get("idealized_coordinator_transport_used") is not True
        or any(boundaries.get(name) is not False for name in (
            "native_event_claim", "radio_or_data_path_graph_claim", "role_necessity_claim",
            "measured_energy_or_latency", "learner_or_simulator_used", "hardware_used",
        ))
        or config.get("output_json")
        != "outputs/p1r_spatial/spatial_event_opportunity_pilot_v2.json"
    ):
        raise ValueError("spatial event boundary or output changed")
    return config


def load_config(path: Path, *, require_committed: bool) -> tuple[dict[str, Any], bytes]:
    raw = _committed_bytes(path) if require_committed else path.read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("spatial event config must be a mapping")
    return validate_config(parsed), raw


def _verify_file(path: Path, specification: Mapping[str, Any]) -> dict[str, Any]:
    expected = _file_spec(specification)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink() or info.st_size != expected["bytes"]:
        raise ValueError(f"spatial source file identity changed: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected["sha256"]:
        raise ValueError(f"spatial source file digest changed: {path}")
    return {"path": str(path), "bytes": info.st_size, "sha256": digest.hexdigest()}


def _source_identities(config: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
    intel = intel_root(data_root)
    freiburg = freiburg_weather_root(data_root) / "_downloads"
    paths = {
        "intel_lab": {
            "data_txt": intel / "data.txt", "mote_locs_txt": intel / "mote_locs.txt",
            "connectivity_txt": intel / "connectivity.txt",
        },
        "freiburg_weather": {
            "data_csv": freiburg / FREIBURG_DATA_NAME,
            "metadata_csv": freiburg / FREIBURG_METADATA_NAME,
        },
    }
    return {
        source: {
            name: _verify_file(path, config["sources"][source]["files"][name])
            for name, path in source_paths.items()
        }
        for source, source_paths in paths.items()
    }


def _safe_output(path: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=ROOT, check=False,
    ).returncode == 0
    if resolved.parent != OUTPUT_ROOT.resolve() or path.exists() or path.is_symlink() or not ignored:
        raise FileExistsError(f"unsafe, tracked, or existing output: {path}")
    return resolved


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    if LAUNCH_STATE[1]:
        raise RuntimeError(f"spatial event pilot requires a clean tree: {LAUNCH_STATE[1]}")
    config, config_raw = load_config(config_path, require_committed=True)
    output = _safe_output(ROOT / config["output_json"])
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed before spatial event compute")
    source_files = _source_identities(config, data_root)
    datasets = {
        "intel_lab": load_intel_dataset(data_root, graph_cfg={"mode": "coord_knn", "k": 4}),
        "freiburg_weather": load_freiburg_weather_dataset(data_root),
    }
    prepared = {
        source: prepare_spatial_source(
            dataset, source, config["sources"][source]["channel"], config["preprocessing"],
            resample_seed=int(config["event_process"]["background_resample_seed"]),
            native_change_threshold=float(
                config["native_change_diagnostic"]["threshold_abs_standardized_innovation"]
            ),
        )
        for source, dataset in datasets.items()
    }
    result = run_spatial_event_opportunity(prepared, config)
    if _repository_state() != LAUNCH_STATE or config_path.read_bytes() != config_raw:
        raise RuntimeError("repository or config changed during spatial event compute")
    retained = {
        **result,
        "config": config,
        "config_file_sha256": _sha256(config_raw),
        "provenance": {
            "git_commit": LAUNCH_STATE[0], "git_status_short": list(LAUNCH_STATE[1]),
            "command": sys.argv, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository_and_config_verified_before_and_after": True,
            "source_files": source_files, "test_partition_used": False,
            "numerical_threads": 1, "simulator_or_hardware_used": False,
        },
    }
    _exclusive_json(output, retained)
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args(argv)
    try:
        config, _ = load_config(args.config.resolve(), require_committed=False)
        if not args.actual:
            print(json.dumps({
                "ready": True, "scientific_run": False, "writes_output": False,
                "sources": sorted(config["sources"]),
                "case_rows": 224 * len(config["event_process"]["validation_seeds"]),
                "test_partition_used": False, "simulator_or_hardware_used": False,
            }, sort_keys=True))
            return 0
        retained = run(args.config.resolve(), resolve_data_root(args.data_root))
        print(json.dumps({
            "decision": retained["gate"]["decision"],
            "source_gates": retained["gate"]["source_gates"],
            "output_json": config["output_json"],
        }, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
