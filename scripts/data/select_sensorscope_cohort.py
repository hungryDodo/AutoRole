#!/usr/bin/env python3
"""Freeze a prospective St Bernard cohort from finalized clock metadata only."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
import resource
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "data")]
import check_stbernard_clock as collector
from autorole.data.sensorscope_cohort import SearchBudgetExceeded, best_cohort_for_window, choose_window, clock_coverage
from autorole.utils.provenance import committed_bytes, repository_state, sha256_path, write_exclusive_json

COHORT_CONFIG = Path("configs/tasks/sensorscope_stbernard_cohort.yaml")
CLOCK_CONFIG = Path("configs/tasks/sensorscope_stbernard_clock_boundary.yaml")
BASE = ROOT / "outputs/p1r_spatial/sensorscope_stbernard_cohort_v1"
CAP, ROW_CAP = 8 << 20, 16 << 20
SOURCES = ("scripts/data/select_sensorscope_cohort.py", "scripts/data/check_stbernard_clock.py", "src/autorole/data/sensorscope_cohort.py", "src/autorole/utils/provenance.py")


class CohortError(RuntimeError): pass


def digest(raw: bytes) -> str: return hashlib.sha256(raw).hexdigest()


def strict_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error: raise CohortError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict): raise CohortError(f"JSON object required: {path}")
    return value


def output_path(mode: str, start: str | None, explicit: Path | None) -> Path:
    name = {"coverage": "coverage", "select": "selection"}.get(mode, f"window_{start}")
    value = explicit.absolute() if explicit else BASE / name
    allowed = {name, name + "_recovery1"}
    if value.parent != BASE or value.name not in allowed:
        raise CohortError("output must be a new fixed cohort stage or _recovery1 directory")
    return collector.deployment.output_guard(value)


def resources() -> dict:
    collector.archive.establish_resources()
    return collector.archive.resource_gate()


def launch(clock_config: Path, command: list[str]) -> tuple[dict, dict, dict]:
    head, dirty = repository_state(ROOT)
    cohort_raw = committed_bytes(COHORT_CONFIG, ROOT, head)
    cohort = yaml.safe_load(cohort_raw)
    if digest(cohort_raw) != "3440825605847be1a829bb291e01f07d61fe9ecf514ea22eab5bd03d7318651b": raise CohortError("frozen cohort config SHA")
    clock, collector_provenance = collector.load(clock_config)
    if collector_provenance["commit"] != head: raise CohortError("collector launch commit differs from cohort launch")
    modules = {name: digest(committed_bytes(ROOT / name, ROOT, head)) for name in SOURCES}
    return cohort, clock, {"commit": head, "git_status": dirty.splitlines(), "command": command, "cohort_config": str(COHORT_CONFIG), "cohort_config_sha256": digest(cohort_raw), "clock_config": str(clock_config), "clock_config_sha256": collector_provenance["config_sha256"], "module_sha256": modules, "collector_provenance": collector_provenance}


def fixed_success(base: Path, stage: str) -> tuple[dict, Path]:
    matches = []
    for name in (stage, stage + "_recovery1"):
        report_path = base / name / "result.json"
        if report_path.is_file() and not report_path.is_symlink() and not any(p.is_symlink() for p in report_path.parents):
            report = strict_json(report_path)
            if report.get("complete") is True: matches.append((report, report_path.parent))
    if len(matches) != 1: raise CohortError(f"exact completed {stage} report required")
    return matches[0]


def matching_finalize(clock: dict, station: int, expected: dict) -> tuple[dict, Path]:
    report, directory = fixed_success(ROOT / clock["cache_root"] / f"station_{station}", "finalize")
    if (report.get("schema") != clock["schema"] or report.get("action") != "clock_finalize" or report.get("station_id") != station or report.get("all_metadata_rows_valid") is not True or report.get("sequence_number_present") is not False
            or report.get("parsed_columns_1based") != list(range(1, 9)) or report.get("weather_values_parsed") is not False
            or report.get("weather_field_text_decoded") is not False or report.get("station_members_decompressed") is not True): raise CohortError(f"station {station}: finalized clock boundary mismatch")
    actual = report.get("provenance", {})
    if any(actual.get(key) != expected.get(key) for key in ("commit", "config", "config_sha256", "module_sha256")):
        raise CohortError(f"station {station}: finalized clock provenance mismatch")
    return report, directory


def rows_from_report(report: dict, directory: Path) -> list[dict]:
    evidence = [x for x in report.get("artifacts", []) if Path(str(x.get("path", ""))).name == "clock_rows.json.gz"]
    if len(evidence) != 1: raise CohortError("clock rows artifact evidence")
    record = evidence[0]; path = directory / "clock_rows.json.gz"
    if not path.is_file() or path.stat().st_size != record.get("size_bytes") or sha256_path(path) != record.get("sha256"): raise CohortError("clock rows artifact SHA/size")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(ROW_CAP + 1)
    if len(raw) > ROW_CAP: raise CohortError("clock rows gzip decode cap")
    try: rows = json.loads(raw)
    except json.JSONDecodeError as error: raise CohortError("clock rows JSON") from error
    summary = report.get("clock_summary", {})
    if (not isinstance(rows, list) or not rows or summary.get("invalid_row_count") != 0
            or summary.get("valid_row_count") != len(rows)):
        raise CohortError("clock rows/count boundary")
    return rows


def candidates(coverage: dict) -> list[str]:
    dates = [date.fromisoformat(day) for days in coverage["station_date_masks"].values() for day in days]
    if not dates: raise CohortError("no clock dates")
    first, last = min(dates), max(dates)
    if (last - first).days + 1 > 93: raise CohortError("candidate calendar span exceeds 93 days")
    return [(first + timedelta(days=offset)).isoformat() for offset in range((last - first).days - 13 + 1)]


def binding_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def coverage_report(cohort: dict, clock: dict, provenance: dict) -> dict:
    ids = cohort["source"]["station_ids"]
    if tuple(ids) != collector.IDS: raise CohortError("fixed 23-station roster")
    masks, ambiguity, diagnostics, bindings = {}, {}, {}, {}
    expected = provenance["collector_provenance"]
    for station in ids:
        report, directory = matching_finalize(clock, station, expected)
        one = clock_coverage({station: rows_from_report(report, directory)})
        masks.update(one["station_date_masks"]); ambiguity.update(one["ambiguous_station_dates"]); diagnostics.update(one["diagnostics"])
        bindings[str(station)] = {"report": binding_path(directory / "result.json"), "report_sha256": sha256_path(directory / "result.json"), "rows_sha256": next(x["sha256"] for x in report["artifacts"] if Path(x["path"]).name == "clock_rows.json.gz")}
    coverage = {"bin_seconds": 600, "bins_per_day": 144, "origin": "source_calendar_00:00", "station_date_masks": masks, "ambiguous_station_dates": ambiguity, "diagnostics": diagnostics, "weather_values_parsed": False, "physical_availability_verified": False}
    return {"complete": True, "mode": "coverage", "provenance": provenance, "coverage": coverage, "candidate_starts": candidates(coverage), "input_bindings": bindings, "weather_values_parsed": False, "source_opportunity": "undetermined"}


def same_provenance(left: dict, right: dict) -> bool:
    keys = ("commit", "cohort_config", "cohort_config_sha256", "clock_config", "clock_config_sha256", "module_sha256")
    collector_keys = ("commit", "config", "config_sha256", "module_sha256")
    return all(left.get(key) == right.get(key) for key in keys) and all(left.get("collector_provenance", {}).get(key) == right.get("collector_provenance", {}).get(key) for key in collector_keys)


def load_coverage(provenance: dict) -> tuple[dict, Path]:
    report, directory = fixed_success(BASE, "coverage")
    if report.get("complete") is not True or report.get("mode") != "coverage" or not same_provenance(report.get("provenance", {}), provenance): raise CohortError("fixed successful coverage provenance")
    return report, directory


def window_report(start: str, provenance: dict) -> dict:
    coverage, coverage_directory = load_coverage(provenance)
    if start not in coverage["candidate_starts"]: raise CohortError("window start outside frozen candidates")
    try:
        result = best_cohort_for_window(coverage["coverage"], start, days=14, minimum_nodes=16, required_bins=116, maximum_search_nodes=1_000_000)
    except SearchBudgetExceeded as error:
        return {"complete": False, "mode": "window", "start": start, "provenance": provenance, "coverage_binding": {"path": binding_path(coverage_directory / "result.json"), "sha256": sha256_path(coverage_directory / "result.json"), "candidate_start": start}, "terminal_error": f"SearchBudgetExceeded: {error}", "source_opportunity": "undetermined_no_maximum_claim", "weather_values_parsed": False}
    return {"complete": True, "mode": "window", "start": start, "provenance": provenance, "coverage_binding": {"path": binding_path(coverage_directory / "result.json"), "sha256": sha256_path(coverage_directory / "result.json"), "candidate_start": start}, "search": result, "weather_values_parsed": False, "source_opportunity": "eligible" if result["qualifies"] else "ineligible_not_method_negative"}


def select_report(provenance: dict) -> dict:
    coverage, coverage_directory = load_coverage(provenance); windows, inputs = [], []
    coverage_sha = sha256_path(coverage_directory / "result.json")
    for start in coverage["candidate_starts"]:
        report, directory = fixed_success(BASE, f"window_{start}")
        binding = {"path": binding_path(coverage_directory / "result.json"), "sha256": coverage_sha, "candidate_start": start}
        if report.get("complete") is not True or report.get("mode") != "window" or report.get("start") != start or report.get("coverage_binding") != binding or not same_provenance(report.get("provenance", {}), provenance): raise CohortError(f"exact completed window required: {start}")
        search = report["search"]
        dates = [(date.fromisoformat(start) + timedelta(days=i)).isoformat() for i in range(14)]
        if search.get("start") != start or search.get("dates") != dates or search.get("minimum_nodes") != 16 or search.get("required_joint_bins_per_day") != 116:
            raise CohortError(f"window search identity differs: {start}")
        inputs.append({"path": binding_path(directory / "result.json"), "sha256": sha256_path(directory / "result.json")})
        windows.append(report["search"])
    selected = choose_window(windows)
    common = {"coverage_binding": {"path": binding_path(coverage_directory / "result.json"), "sha256": coverage_sha}, "window_inputs": inputs}
    if selected is None: return {**common, "complete": True, "mode": "select", "provenance": provenance, "selected": None, "source_opportunity": "ineligible_not_method_negative", "weather_values_parsed": False}
    dates = selected["dates"]
    return {**common, "complete": True, "mode": "select", "provenance": provenance, "selected": {"cohort_ids": selected["cohort_ids"], "window_start": selected["start"], "fit_dates": dates[:7], "development_dates": dates[7:]}, "source_opportunity": "eligible_weather_still_closed", "weather_values_parsed": False}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("mode", choices=("coverage", "window", "select")); parser.add_argument("--start"); parser.add_argument("--output", type=Path); parser.add_argument("--clock-config", type=Path, default=CLOCK_CONFIG)
    args = parser.parse_args()
    if (args.mode == "window") != bool(args.start): raise SystemExit("--start is required only for window mode")
    output = output_path(args.mode, args.start, args.output); started = time.monotonic(); cohort, clock, provenance = launch(args.clock_config, sys.argv)
    try:
        runtime = resources()
        report = coverage_report(cohort, clock, provenance) if args.mode == "coverage" else window_report(args.start, provenance) if args.mode == "window" else select_report(provenance)
        report["resources"] = runtime
    except Exception as error:
        report = {"complete": False, "mode": args.mode, "provenance": provenance, "terminal_error": f"{type(error).__name__}: {error}", "weather_values_parsed": False}
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, external_process_timeout_seconds=25, late=False)
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, late=True, terminal_error="StageBudgetExceeded: cohort stage exceeded 25 seconds")
    raw = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    if len(raw) > CAP:
        report = {"complete": False, "mode": args.mode, "provenance": provenance, "terminal_error": "OutputCapExceeded: cohort report exceeds 8 MiB", "weather_values_parsed": False, "late": False, "external_process_timeout_seconds": 25}
    write_exclusive_json(output / "result.json", report)
    return 0 if report["complete"] else 1


if __name__ == "__main__": raise SystemExit(main())
