"""Role-segmented energy summaries for accepted PPK2 marker captures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from autorole.hardware.ppk2_calibration import PPK2Calibration
from autorole.hardware.exact_power_session import validate_completed_service_session
from autorole.hardware.power_profile_contract import (
    exploratory_power_profile_binding,
    load_power_profile_build_manifest,
    validate_power_profile_binding,
)
from autorole.hardware.ppk2_trace import (
    MAX_PREAMBLE_PULSE_SAMPLES,
    MIN_MARKER_PULSE_SAMPLES,
    SAMPLE_RATE_HZ,
    summarize_ppk2_markers,
    summarize_ppk2_words,
)


DEFAULT_ROLE_ORDER = ("sleep", "sentinel", "scout", "relay", "reporter")


def _high_runs(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    changes = np.diff(np.pad(np.asarray(states, dtype=np.int8), (1, 1)))
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_window(
    values: np.ndarray,
    calibration: PPK2Calibration,
    voltage_mv: int,
    start: int,
    end: int,
) -> dict:
    current_ua = calibration.current_ua(values[start:end], voltage_mv)
    duration_s = current_ua.size / SAMPLE_RATE_HZ
    charge_uc = float(current_ua.sum() / SAMPLE_RATE_HZ)
    voltage_v = voltage_mv / 1000.0
    return {
        "start_sample": start,
        "end_sample": end,
        "sample_count": int(current_ua.size),
        "duration_s": duration_s,
        "mean_current_ua": float(current_ua.mean()),
        "median_current_ua": float(np.median(current_ua)),
        "p95_current_ua": float(np.quantile(current_ua, 0.95)),
        "p99_current_ua": float(np.quantile(current_ua, 0.99)),
        "peak_abs_current_ua": float(np.max(np.abs(current_ua))),
        "charge_uc": charge_uc,
        "mean_power_uw": float(voltage_v * current_ua.mean()),
        "energy_uj": voltage_v * charge_uc,
    }


def _marker_burst_energy(
    values: np.ndarray,
    calibration: PPK2Calibration,
    voltage_mv: int,
    packed: np.ndarray,
    bit: int,
    start: int,
    end: int,
    idle_power_uw: float,
) -> dict:
    state = ((packed[start:end] >> bit) & 1).astype(np.uint8)
    starts, ends = _high_runs(state)
    clipped = bool(state.size and (state[0] or state[-1]))
    widths = ends - starts
    bursts = []
    for relative_start, relative_end in zip(starts, ends):
        row = _current_window(
            values,
            calibration,
            voltage_mv,
            start + int(relative_start),
            start + int(relative_end),
        )
        row["idle_subtracted_energy_uj"] = float(
            row["energy_uj"] - idle_power_uw * row["duration_s"]
        )
        bursts.append(row)
    energies = np.asarray(
        [row["idle_subtracted_energy_uj"] for row in bursts], dtype=np.float64
    )
    return {
        "marker_bit": bit,
        "burst_count": len(bursts),
        "active_samples": int(widths.sum()),
        "short_burst_count": int(np.count_nonzero(widths < MIN_MARKER_PULSE_SAMPLES)),
        "boundary_clipped": clipped,
        "total_energy_uj": float(sum(row["energy_uj"] for row in bursts)),
        "idle_subtracted_total_energy_uj": float(energies.sum()),
        "idle_subtracted_median_energy_per_burst_uj": (
            float(np.median(energies)) if energies.size else None
        ),
        "idle_subtracted_p95_energy_per_burst_uj": (
            float(np.quantile(energies, 0.95)) if energies.size else None
        ),
    }


def summarize_role_energy(
    words: np.ndarray,
    metadata: Mapping[str, str],
    voltage_mv: int,
    role_order: Sequence[str] = DEFAULT_ROLE_ORDER,
    *,
    allow_framed_prefix: bool = False,
) -> dict:
    """Validate the raw trace and split energy by D5 role-transition framing."""
    values = np.asarray(words, dtype=np.uint32).reshape(-1)
    integrity = summarize_ppk2_words(values)
    markers = summarize_ppk2_markers(values)
    if not integrity.valid:
        raise ValueError("PPK2 raw integrity gate failed")
    if not markers.valid:
        raise ValueError("PPK2 full marker framing gate failed")
    if markers.ignored_framed_prefix_gate_run_count and not allow_framed_prefix:
        raise ValueError("framed prefix requires successful service-session evidence")
    if not role_order:
        raise ValueError("role_order must not be empty")

    gate_start = int(markers.trial_gate_start_index)
    gate_end = int(markers.trial_gate_end_index)
    packed = (values >> 24) & 0xFF
    schedule = ((packed >> 5) & 1).astype(np.uint8)
    schedule_starts, schedule_ends = _high_runs(schedule)
    inside = (schedule_starts >= gate_start) & (schedule_starts < gate_end)
    schedule_starts = schedule_starts[inside]
    schedule_ends = schedule_ends[inside]
    if schedule_starts.size != len(role_order):
        raise ValueError(
            f"expected {len(role_order)} D5 role pulses, observed {schedule_starts.size}"
        )
    widths = schedule_ends - schedule_starts
    if np.any(
        (widths < MIN_MARKER_PULSE_SAMPLES) | (widths > MAX_PREAMBLE_PULSE_SAMPLES)
    ):
        raise ValueError("D5 role pulse width is outside the accepted bound")

    calibration = PPK2Calibration.from_metadata(metadata)
    boundaries = [int(index) for index in schedule_starts] + [gate_end]
    role_rows = []
    for index, role in enumerate(role_order):
        start, end = boundaries[index], boundaries[index + 1]
        row = {"role": str(role), **_current_window(values, calibration, voltage_mv, start, end)}
        role_bits = packed[start:end]
        for bit, names in (
            (1, ("sensing",)),
            (2, ("inference",)),
            (3, ("message", "transmit_prepare")),
            (4, ("mailbox", "receive_prepare")),
        ):
            state = ((role_bits >> bit) & 1).astype(np.uint8)
            starts, _ = _high_runs(state)
            for name in names:
                row[f"{name}_burst_count"] = int(starts.size)
                row[f"{name}_active_samples"] = int(state.sum())
        role_rows.append(row)

    sleep_rows = [row for row in role_rows if row["role"].lower() == "sleep"]
    if len(sleep_rows) != 1:
        raise ValueError("role_order must contain exactly one sleep baseline")
    idle_power_uw = float(sleep_rows[0]["mean_power_uw"])
    for row in role_rows:
        row["idle_subtracted_energy_uj"] = float(
            row["energy_uj"] - idle_power_uw * row["duration_s"]
        )
        for bit, name in ((1, "sensing"), (2, "inference"), (3, "message"), (4, "mailbox")):
            row[f"{name}_marker_energy"] = _marker_burst_energy(
                values,
                calibration,
                voltage_mv,
                packed,
                bit=bit,
                start=int(row["start_sample"]),
                end=int(row["end_sample"]),
                idle_power_uw=idle_power_uw,
            )

    return {
        "schema": "autorole.ppk2-role-energy",
        "schema_version": 1,
        "paper_eligible": False,
        "voltage_mv": voltage_mv,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "conversion": "factory_metadata_formula_unfiltered",
        "factory_calibrated_flag": calibration.calibrated_flag,
        "requires_official_app_csv_golden": True,
        "raw_integrity": integrity.as_dict(),
        "markers": markers.as_dict(),
        "trial": _current_window(values, calibration, voltage_mv, gate_start, gate_end),
        "idle_reference_power_uw": idle_power_uw,
        "role_order": list(role_order),
        "roles": role_rows,
    }


def add_operator_batch_contract(
    summary: dict,
    repeats: int,
    contract: str = "operator_batch_v1",
    evidence: Mapping[str, object] | None = None,
) -> dict:
    """Annotate marker-batch energy with an explicit per-operation divisor."""
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError("operator batch repeats must be a positive integer")
    if not isinstance(contract, str) or not contract.strip():
        raise ValueError("operator batch contract must be non-empty")
    binding = validate_power_profile_binding(evidence, verify_files=True)
    bound_repeats = binding.get("operator_batch_repeats")
    bound_contract = binding.get("operator_batch_contract")
    if bound_repeats is not None and (
        repeats != bound_repeats or contract != bound_contract
    ):
        raise ValueError("operator batch divisor does not match bound profile evidence")
    summary["operator_batch"] = {
        "contract": contract,
        "repeats_per_burst": repeats,
        "energy_method": "idle_subtracted_marker_batch_energy_divided_by_repeat_count",
        "evidence_class": binding["evidence_class"],
        "calibration_evidence_eligible": binding["calibration_evidence_eligible"],
        "firmware_sha256": binding["firmware_sha256"],
        "build_manifest_sha256": binding["build_manifest_sha256"],
        "all_role_operators_complete": True,
    }
    for role in summary.get("roles", []):
        derived = {}
        for name in ("sensing", "inference", "message", "mailbox"):
            marker = role[f"{name}_marker_energy"]
            burst_count = int(marker["burst_count"])
            derivation_valid = not bool(marker["boundary_clipped"])
            if not derivation_valid:
                summary["operator_batch"]["all_role_operators_complete"] = False
            total_operations = burst_count * repeats if derivation_valid else 0
            total_energy = float(marker["idle_subtracted_total_energy_uj"])
            median_batch = marker["idle_subtracted_median_energy_per_burst_uj"]
            p95_batch = marker["idle_subtracted_p95_energy_per_burst_uj"]
            derived[name] = {
                "burst_count": burst_count,
                "repeats_per_burst": repeats,
                "total_operations": total_operations,
                "derivation_valid": derivation_valid,
                "idle_subtracted_mean_energy_per_operation_uj": (
                    total_energy / total_operations if total_operations else None
                ),
                "idle_subtracted_median_batch_energy_per_operation_uj": (
                    float(median_batch) / repeats
                    if derivation_valid and median_batch is not None
                    else None
                ),
                "idle_subtracted_p95_batch_energy_per_operation_uj": (
                    float(p95_batch) / repeats
                    if derivation_valid and p95_batch is not None
                    else None
                ),
            }
        role["operator_batch_energy"] = derived
    return summary


def analyze_role_capture(
    run_dir: str | Path,
    output: str | Path | None = None,
    role_order: Sequence[str] = DEFAULT_ROLE_ORDER,
    provenance: Mapping[str, object] | None = None,
    power_profile_manifest: str | Path | None = None,
    unsafe_exploratory: bool = False,
) -> dict:
    directory = Path(run_dir)
    raw_path = directory / "samples.raw32le"
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    voltage_mv = int(manifest["config"]["voltage_mv"])
    values = np.memmap(raw_path, mode="r", dtype="<u4")
    binding = validate_power_profile_binding(
        manifest.get("power_profile"), verify_files=True
    )
    if power_profile_manifest is not None:
        requested_binding = load_power_profile_build_manifest(power_profile_manifest)
        if binding != requested_binding:
            raise ValueError(
                "analysis build manifest does not exactly match capture-bound firmware evidence"
            )
    marker_preview = summarize_ppk2_markers(values)
    service_evidence = None
    if marker_preview.ignored_framed_prefix_gate_run_count:
        service_evidence = validate_completed_service_session(
            directory,
            build_manifest_sha256=str(binding["build_manifest_sha256"]),
            hex_sha256=str(binding["hex_sha256"]),
        )
    summary = summarize_role_energy(
        values,
        manifest["metadata"],
        voltage_mv,
        role_order,
        allow_framed_prefix=service_evidence is not None,
    )
    summary["capture_manifest"] = str(manifest_path)
    summary["capture_status"] = manifest.get("status")
    summary["raw_sha256"] = _sha256(raw_path)
    summary["provenance"] = dict(provenance or {})
    summary["service_session_evidence"] = service_evidence

    requested_firmware = summary["provenance"].get("firmware_sha256")
    bound_firmware = binding.get("firmware_sha256")
    if requested_firmware is not None and (
        not isinstance(requested_firmware, str)
        or bound_firmware is None
        or requested_firmware.lower() != bound_firmware
    ):
        raise ValueError("requested firmware SHA-256 does not match capture evidence")

    requested_repeats = summary["provenance"].get("operator_batch_repeats")
    requested_contract = summary["provenance"].get("operator_batch_contract")
    repeats = binding.get("operator_batch_repeats")
    contract = binding.get("operator_batch_contract")
    if requested_repeats is not None:
        if repeats is None:
            if not unsafe_exploratory:
                raise ValueError(
                    "unverified operator batch requires explicit unsafe_exploratory"
                )
            binding = exploratory_power_profile_binding(
                requested_firmware if isinstance(requested_firmware, str) else None,
                requested_repeats,
                str(requested_contract or "operator_batch_v1"),
            )
            repeats = binding["operator_batch_repeats"]
            contract = binding["operator_batch_contract"]
        elif requested_repeats != repeats:
            raise ValueError("operator batch repeats do not match capture evidence")
    if requested_contract is not None and requested_contract != contract:
        raise ValueError("operator batch contract does not match capture evidence")

    summary["power_profile_evidence"] = binding
    summary["calibration_evidence_eligible"] = bool(
        binding["calibration_evidence_eligible"]
    )
    if repeats is not None:
        add_operator_batch_contract(
            summary,
            int(repeats),
            str(contract),
            evidence=binding,
        )
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(destination)
    return summary


def _sample_stats(values: Sequence[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if not array.size or np.any(~np.isfinite(array)):
        raise ValueError("capture-series statistics require finite non-empty values")
    mean = float(array.mean())
    sample_sd = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {
        "count": int(array.size),
        "mean": mean,
        "sample_sd": sample_sd,
        "cv_percent": sample_sd / abs(mean) * 100.0 if abs(mean) > 1e-12 else None,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def aggregate_role_captures(
    run_dirs: Sequence[str | Path],
    *,
    output: str | Path | None = None,
) -> dict:
    """Aggregate already-validated per-capture summaries across independent power cycles."""
    directories = tuple(Path(path) for path in run_dirs)
    if not directories:
        raise ValueError("at least one role capture is required")
    summaries = [
        json.loads((directory / "role_energy.json").read_text(encoding="utf-8"))
        for directory in directories
    ]
    role_order = summaries[0].get("role_order")
    expected = {
        "schema": summaries[0].get("schema"),
        "schema_version": summaries[0].get("schema_version"),
        "voltage_mv": summaries[0].get("voltage_mv"),
        "sample_rate_hz": summaries[0].get("sample_rate_hz"),
        "role_order": role_order,
    }
    if expected["schema"] != "autorole.ppk2-role-energy" or not role_order:
        raise ValueError("capture series contains an unsupported role-energy summary")
    for summary in summaries:
        actual = {key: summary.get(key) for key in expected}
        if actual != expected:
            raise ValueError("capture series mixes incompatible role-energy contracts")
        if summary.get("capture_status") != "complete":
            raise ValueError("capture series contains an incomplete acquisition")
        if not summary.get("raw_integrity", {}).get("valid"):
            raise ValueError("capture series contains invalid raw integrity")
        if not summary.get("markers", {}).get("valid"):
            raise ValueError("capture series contains invalid marker framing")
    batch_contract = summaries[0].get("operator_batch")
    if any(summary.get("operator_batch") != batch_contract for summary in summaries):
        raise ValueError("capture series mixes incompatible operator-batch contracts")
    profile_evidence = summaries[0].get("power_profile_evidence")
    if any(summary.get("power_profile_evidence") != profile_evidence for summary in summaries):
        raise ValueError("capture series mixes incompatible firmware/profile evidence")

    role_rows = []
    for role_index, role in enumerate(role_order):
        rows = [summary["roles"][role_index] for summary in summaries]
        if any(row.get("role") != role for row in rows):
            raise ValueError("capture series role rows do not match role_order")
        inference = [
            row["inference_marker_energy"][
                "idle_subtracted_median_energy_per_burst_uj"
            ]
            for row in rows
        ]
        inference_values = [float(value) for value in inference if value is not None]
        role_result = {
            "role": role,
            "mean_power_uw": _sample_stats(
                [float(row["mean_power_uw"]) for row in rows]
            ),
            "idle_subtracted_energy_uj": _sample_stats(
                [float(row["idle_subtracted_energy_uj"]) for row in rows]
            ),
            "inference_median_energy_per_burst_uj": (
                _sample_stats(inference_values) if inference_values else None
            ),
            "inference_burst_counts": [
                int(row["inference_marker_energy"]["burst_count"])
                for row in rows
            ],
        }
        if batch_contract is not None:
            role_result["operator_batch_mean_energy_per_operation_uj"] = {}
            for name in ("sensing", "inference", "message", "mailbox"):
                values = [
                    row["operator_batch_energy"][name][
                        "idle_subtracted_mean_energy_per_operation_uj"
                    ]
                    for row in rows
                ]
                finite = [float(value) for value in values if value is not None]
                role_result["operator_batch_mean_energy_per_operation_uj"][name] = (
                    _sample_stats(finite) if finite else None
                )
        role_rows.append(role_result)

    result = {
        "schema": "autorole.ppk2-role-energy-series",
        "schema_version": 1,
        "paper_eligible": all(bool(summary.get("paper_eligible")) for summary in summaries),
        "calibration_evidence_eligible": all(
            bool(summary.get("calibration_evidence_eligible")) for summary in summaries
        ),
        "factory_calibrated_flag": all(
            bool(summary.get("factory_calibrated_flag")) for summary in summaries
        ),
        "requires_official_app_csv_golden": True,
        "capture_count": len(summaries),
        "voltage_mv": expected["voltage_mv"],
        "sample_rate_hz": expected["sample_rate_hz"],
        "role_order": list(role_order),
        "run_dirs": [str(directory) for directory in directories],
        "raw_sha256": [str(summary["raw_sha256"]) for summary in summaries],
        "roles": role_rows,
        "power_profile_evidence": profile_evidence,
    }
    if batch_contract is not None:
        result["operator_batch"] = batch_contract
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(destination)
    return result


__all__ = [
    "DEFAULT_ROLE_ORDER",
    "add_operator_batch_contract",
    "aggregate_role_captures",
    "analyze_role_capture",
    "summarize_role_energy",
]
