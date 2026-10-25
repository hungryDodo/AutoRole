#!/usr/bin/env python3
"""Frozen, date-scoped Ta preparation from authenticated retained station members."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import zlib

import numpy as np
import yaml
import audit_sensorscope_metadata as archive
import audit_sensorscope_deployment as deployment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from autorole.data.sensorscope_temperature import aggregate_temperature_records
from autorole.data.sensorscope_processing import CANDIDATES
from autorole.utils.provenance import committed_bytes, repository_state, file_evidence

CONFIG = ROOT / "configs/tasks/sensorscope_processing_opportunity_v1.yaml"
BASE = ROOT / "outputs/p1r_spatial/sensorscope_processing_opportunity_v1"
IDS = (3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 25, 28, 29, 31, 32)
SOURCES = ("scripts/data/prepare_sensorscope_processing.py", "scripts/data/evaluate_sensorscope_processing.py",
           "src/autorole/data/sensorscope_temperature.py", "src/autorole/data/sensorscope_processing.py",
           "src/autorole/data/sensorscope_clock.py", "src/autorole/utils/provenance.py",
           "scripts/data/audit_sensorscope_metadata.py", "scripts/data/audit_sensorscope_deployment.py")
ARRAYS = ("means", "raw_counts", "valid_counts", "invalid_numeric_counts", "out_of_range_counts")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bound_json(binding):
    path = ROOT / binding["path"]
    if path.is_symlink() or any(p.is_symlink() for p in path.parents) or not path.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("unsafe retained input")
    raw = path.read_bytes()
    if sha(raw) != binding["sha256"]:
        raise ValueError("retained input SHA")
    return json.loads(raw)


def load_protocol(path=CONFIG):
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(path, ROOT, head)
    cfg = yaml.safe_load(raw)
    if cfg.get("schema") != "autorole.sensorscope.processing-opportunity.v1" or cfg.get("status") != "frozen_development_screen" or cfg["access"].get("current_authorization") != "temperature9_exact_cohort_dates_under_this_frozen_protocol":
        raise ValueError("draft or unfrozen protocol refused")
    if tuple(cfg["source"]["station_ids"]) != IDS or cfg["access"]["allowed_weather_columns_1based"] != [9] or cfg["access"]["metadata_columns_1based"] != list(range(1, 9)):
        raise ValueError("source field boundary")
    quality = cfg["quality"]
    if quality["temperature_range_celsius"] != [-20, 60] or quality["bin_seconds"] != 600 or quality["bins_per_calendar_day"] != 144 or quality["minimum_joint_bins_per_day"] != 116 or cfg["candidates"] != list(CANDIDATES):
        raise ValueError("frozen quality/candidate rule")
    if cfg["resources"] != {"stage_seconds": 25, "virtual_memory_mib": 1024, "numeric_threads": 1, "nice": 19, "io": "idle", "minimum_memavailable_gib": 3, "maximum_memory_psi_avg10_percent": .1, "maximum_output_bytes_per_stage": 8388608}:
        raise ValueError("resource boundary")
    selection = bound_json(cfg["source"]["cohort_selection"])
    proof = bound_json(cfg["source"]["independent_cohort_proof"])
    selected = selection["selected"]
    if selection.get("complete") is not True or selected["cohort_ids"] != list(IDS) or proof["selection_sha256"] != cfg["source"]["cohort_selection"]["sha256"]:
        raise ValueError("cohort selection/proof identity")
    if cfg["source"]["fit_dates"] != selected["fit_dates"] or cfg["source"]["development_dates"] != selected["development_dates"] or len(selected["fit_dates"]) != 7 or len(selected["development_dates"]) != 7 or set(selected["fit_dates"]) & set(selected["development_dates"]):
        raise ValueError("source-calendar split boundary")
    api_raw = (ROOT / "outputs/p1r_spatial/sensorscope_metadata_v1/api.json").read_bytes()
    if len(api_raw) != 3750 or sha(api_raw) != archive.API_SHA256:
        raise ValueError("source rights snapshot")
    api = json.loads(api_raw)
    if api["metadata"]["license"]["id"] != "cc-by-4.0" or api["metadata"]["access_right"] != "open":
        raise ValueError("source rights boundary")
    return cfg, {"commit": head, "git_status": dirty.splitlines(), "config": str(path.resolve().relative_to(ROOT)),
                 "config_sha256": sha(raw), "module_sha256": {name: sha(committed_bytes(ROOT / name, ROOT, head)) for name in SOURCES},
                 "argv": sys.argv, "runtime": {"python": sys.version, "executable": sys.executable,
                 "numpy": np.__version__, "pyyaml": yaml.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION}}


def resources():
    archive.establish_resources()
    return archive.resource_gate()


def stage_output(mode, station=None, explicit=None):
    if mode == "station":
        if station not in IDS:
            raise ValueError("station outside cohort")
        name = f"station_{station}"
    else:
        name = {"assemble": "prepared", "evaluate": "evaluation"}[mode]
    output = explicit.absolute() if explicit is not None else BASE / name
    if output.parent != BASE or output.name not in (name, name + "_recovery1"):
        raise ValueError("output outside the fixed stage")
    return deployment.output_guard(output)


def report_finish(output, report, started):
    report.update(elapsed_seconds=time.monotonic() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25, artifacts=[file_evidence(p, purpose="processing_stage") for p in sorted(output.iterdir()) if p.is_file()])
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded")
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if len(raw) + sum(p.stat().st_size for p in output.iterdir() if p.is_file()) > 8 << 20:
        raise ValueError("stage output cap")
    archive.exclusive(output / "result.json", raw)
    return report


def fixed_success(stage):
    matches = []
    for name in (stage, stage + "_recovery1"):
        path = BASE / name / "result.json"
        if path.is_file():
            if path.is_symlink() or any(p.is_symlink() for p in path.parents):
                raise ValueError("symlinked retained stage")
            report = json.loads(path.read_text())
            if report.get("complete"):
                matches.append((report, path.parent))
    if len(matches) != 1:
        raise ValueError("exactly one completed retained stage required")
    return matches[0]


def same_launch(left, right):
    return all(left.get(key) == right.get(key) for key in ("commit", "config_sha256", "module_sha256"))


def authenticated_station(cfg, station):
    if station not in IDS or station not in cfg["source"]["station_ids"]:
        raise ValueError("station outside cohort")
    replay = bound_json(cfg["source"]["independent_clock_replay"])
    meta = replay["stations"][str(station)]
    path = ROOT / meta["finalize"]
    expected_parent = ROOT / cfg["source"]["clock_cache"] / f"station_{station}"
    if path.parent.parent != expected_parent or path.parent.name not in ("finalize", "finalize_recovery1") or path.name != "result.json":
        raise ValueError("retained station path identity")
    final_raw = path.read_bytes()
    if sha(final_raw) != meta["finalize_sha256"]:
        raise ValueError("finalize report SHA")
    final = json.loads(final_raw)
    if not final["complete"] or not final["all_metadata_rows_valid"] or final["parsed_columns_1based"] != list(range(1, 9)) or final["weather_values_parsed"] or final["station_id"] != station:
        raise ValueError("clock source boundary")
    raw_path = path.parent / "station.raw.bin"
    if raw_path.is_symlink() or any(p.is_symlink() for p in raw_path.parents) or raw_path.stat().st_size > 4 << 20:
        raise ValueError("raw member bound")
    raw = raw_path.read_bytes()
    if sha(raw) != meta["raw_sha256"] or len(raw) != final["entry"]["uncompressed_size"] or zlib.crc32(raw) & 0xffffffff != final["entry"]["crc32"]:
        raise ValueError("raw SHA/size/CRC before Ta parser")
    return raw, final, [file_evidence(p, purpose="authenticated_clock_source") for p in (path, raw_path)]


def prepare_station(cfg, provenance, output, station):
    output = stage_output("station", station, output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"schema": "autorole.sensorscope.temperature-station.v1", "complete": False, "station_id": station,
              "provenance": provenance, "temperature_parsed_columns_1based": [9], "other_weather_field_text_decoded": False}
    try:
        report["resources"] = resources()
        raw, final, bindings = authenticated_station(cfg, station)
        dates = cfg["source"]["fit_dates"] + cfg["source"]["development_dates"]
        parsed = aggregate_temperature_records(raw, station, dates, *cfg["quality"]["temperature_range_celsius"])
        if parsed["metadata_rows"] != final["clock_summary"]["valid_row_count"]:
            raise ValueError("metadata row identity")
        np.savez_compressed(output / "station.npz", **{key: parsed[key] for key in ARRAYS})
        report.update(input_bindings=bindings, dates=dates, metadata_rows=parsed["metadata_rows"],
                      permitted_temperature_rows=parsed["permitted_temperature_rows"], complete=True,
                      daily_counts={key: parsed[key].reshape(len(dates), 144).sum(axis=1).tolist() for key in ARRAYS[1:]})
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return report_finish(output, report, started)


def station_arrays(report, directory, size):
    path = directory / "station.npz"
    binding = next(item for item in report["artifacts"] if Path(item["path"]).name == path.name)
    if path.stat().st_size != binding["size_bytes"] or sha(path.read_bytes()) != binding["sha256"]:
        raise ValueError("station array SHA/size")
    with np.load(path, allow_pickle=False) as stored:
        result = {key: stored[key].copy() for key in ARRAYS}
    if any(array.shape != (size,) for array in result.values()):
        raise ValueError("station array shape")
    for key in ARRAYS[1:]:
        values = result[key]
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError("station count domain")
    if not np.array_equal(result["raw_counts"], result["valid_counts"] + result["invalid_numeric_counts"] + result["out_of_range_counts"]):
        raise ValueError("raw/quality count conservation")
    if not np.array_equal(np.isfinite(result["means"]), result["valid_counts"] > 0) or np.isinf(result["means"]).any():
        raise ValueError("mean/valid-count correspondence")
    if (result["means"][np.isfinite(result["means"])] < -20).any() or (result["means"][np.isfinite(result["means"])] > 60).any():
        raise ValueError("admissible mean range")
    return result


def assemble(cfg, provenance, output):
    output = stage_output("assemble", explicit=output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"schema": "autorole.sensorscope.processing-prepared.v1", "complete": False,
              "provenance": provenance, "temperature_parsed_columns_1based": [9], "other_weather_field_text_decoded": False}
    try:
        report["resources"] = resources()
        dates = cfg["source"]["fit_dates"] + cfg["source"]["development_dates"]
        rows, bindings = [], []
        for station in cfg["source"]["station_ids"]:
            item, directory = fixed_success(f"station_{station}")
            if item["station_id"] != station or item["dates"] != dates or not same_launch(item["provenance"], provenance) or item["temperature_parsed_columns_1based"] != [9] or item["other_weather_field_text_decoded"]:
                raise ValueError("station launch/date/field boundary")
            rows.append(station_arrays(item, directory, len(dates) * 144))
            bindings.append(file_evidence(directory / "result.json", purpose="temperature_station_report"))
        data = {key: np.stack([item[key] for item in rows], axis=1) for key in ARRAYS}
        mask = np.isfinite(data["means"]).all(axis=1)
        daily = mask.reshape(len(dates), 144).sum(axis=1)
        fit_bins = len(cfg["source"]["fit_dates"]) * 144
        np.savez_compressed(output / "prepared.npz", **data, station_ids=np.array(cfg["source"]["station_ids"], dtype=np.int16), dates=np.array(dates), fit_bins=np.array(fit_bins))
        report.update(complete=True, task_eligible=bool((daily >= cfg["quality"]["minimum_joint_bins_per_day"]).all()),
                      station_ids=cfg["source"]["station_ids"], dates=dates, fit_bins=fit_bins, daily_joint_admissible_bins=daily.tolist(),
                      input_bindings=bindings, policy_scores_computed=False,
                      offline_fit_record_events=int(data["raw_counts"][:fit_bins].sum()), offline_fit_report_events=fit_bins * len(rows))
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    return report_finish(output, report, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("station", "assemble"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--station", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.mode == "station") != (args.station is not None):
        parser.error("--station is required only for station mode")
    cfg, provenance = load_protocol(args.config)
    output = stage_output(args.mode, args.station, args.output)
    result = prepare_station(cfg, provenance, output, args.station) if args.mode == "station" else assemble(cfg, provenance, output)
    print(json.dumps({"complete": result["complete"], "task_eligible": result.get("task_eligible"), "error": result.get("terminal_error")}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
