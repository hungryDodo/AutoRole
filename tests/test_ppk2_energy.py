from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.ppk2_energy import (
    DEFAULT_ROLE_ORDER,
    add_operator_batch_contract,
    aggregate_role_captures,
    analyze_role_capture,
    summarize_role_energy,
)
from autorole.hardware.power_profile_contract import load_power_profile_build_manifest


ROOT = Path(__file__).resolve().parents[1]


def _word(adc: int, value_range: int, counter: int, digital: int) -> int:
    return adc | (value_range << 14) | (counter << 18) | (digital << 24)


def _metadata() -> dict[str, str]:
    fields = {"Calibrated": "1", "HW": "33591", "mode": "2", "VDD": "3000"}
    defaults = {"R": 1000.0, "GS": 0.0, "GI": 1.0, "O": 0.0, "S": 0.0, "I": 0.0, "UG": 1.0}
    for prefix, value in defaults.items():
        for index in range(5):
            fields[f"{prefix}{index}"] = str(value)
    return fields


def _role_words() -> list[int]:
    digital = [0] * 20
    adc = [10] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 20)
        digital.extend([0] * 20)
        adc.extend([10] * 40)
    for role_index in range(5):
        for sample in range(100):
            bits = 1
            if sample < 10:
                bits |= 1 << 5
            if role_index > 0:
                bits |= 1 << 1
            if role_index > 0 and 20 <= sample < 30:
                bits |= 1 << 2
            digital.append(bits)
            adc.append(10 + role_index * 10)
    digital.extend([0] * 20)
    adc.extend([10] * 20)
    return [
        _word(value, 0, index % 64, bits)
        for index, (value, bits) in enumerate(zip(adc, digital))
    ]


def _capture_dir(tmp_path: Path, power_profile: dict | None = None) -> Path:
    run_dir = tmp_path / "capture"
    run_dir.mkdir()
    words = _role_words()
    (run_dir / "samples.raw32le").write_bytes(
        b"".join(word.to_bytes(4, "little") for word in words)
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "config": {"voltage_mv": 3000},
                "metadata": _metadata(),
                "power_profile": power_profile,
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def _verified_profile(tmp_path: Path, repeats: int = 256) -> dict[str, object]:
    build_dir = tmp_path / "build"
    (build_dir / "zephyr").mkdir(parents=True)
    hex_path = build_dir / "zephyr/zephyr.hex"
    hex_path.write_bytes(b":020000040000FA\n:00000001FF\n")
    digest = hashlib.sha256(hex_path.read_bytes()).hexdigest()
    manifest_path = build_dir / "power_profile_build_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "autorole.power-profile-build",
                "schema_version": 1,
                "hex_path": "zephyr/zephyr.hex",
                "hex_sha256": digest,
                "firmware_sha256": digest,
                "operator_batch_contract": "operator_batch_v1",
                "operator_batch_repeats": repeats,
                "gpio_markers_enabled": True,
                "uart_markers_enabled": False,
                "logging_enabled": False,
            }
        ),
        encoding="utf-8",
    )
    return load_power_profile_build_manifest(manifest_path)


def test_role_energy_uses_d5_boundaries_and_sleep_reference():
    summary = summarize_role_energy(_role_words(), _metadata(), voltage_mv=3000)

    assert summary["raw_integrity"]["valid"] is True
    assert summary["markers"]["valid"] is True
    assert [row["role"] for row in summary["roles"]] == list(DEFAULT_ROLE_ORDER)
    assert summary["roles"][0]["idle_subtracted_energy_uj"] == pytest.approx(0.0)
    assert summary["roles"][-1]["energy_uj"] > summary["roles"][0]["energy_uj"]
    assert summary["roles"][1]["inference_burst_count"] == 1
    inference = summary["roles"][1]["inference_marker_energy"]
    assert inference["burst_count"] == 1
    assert inference["active_samples"] == 10
    assert inference["short_burst_count"] == 0
    assert inference["boundary_clipped"] is False
    assert inference["idle_subtracted_total_energy_uj"] > 0
    assert summary["roles"][0]["inference_marker_energy"]["burst_count"] == 0
    assert summary["roles"][1]["sensing_marker_energy"]["burst_count"] == 1
    assert summary["roles"][1]["message_marker_energy"]["burst_count"] == 0
    assert summary["roles"][1]["mailbox_marker_energy"]["burst_count"] == 0


def test_operator_batch_contract_divides_marker_energy_by_repeat_count():
    summary = summarize_role_energy(_role_words(), _metadata(), voltage_mv=3000)

    add_operator_batch_contract(summary, repeats=256)

    sentinel = summary["roles"][1]
    inference = sentinel["inference_marker_energy"]
    derived = sentinel["operator_batch_energy"]["inference"]
    assert summary["operator_batch"]["contract"] == "operator_batch_v1"
    assert derived["total_operations"] == 256
    assert derived["idle_subtracted_mean_energy_per_operation_uj"] == pytest.approx(
        inference["idle_subtracted_total_energy_uj"] / 256
    )
    assert summary["operator_batch"]["calibration_evidence_eligible"] is False


def test_operator_batch_contract_rejects_boundary_clipped_derived_energy():
    summary = summarize_role_energy(_role_words(), _metadata(), voltage_mv=3000)
    summary["roles"][1]["inference_marker_energy"]["boundary_clipped"] = True

    add_operator_batch_contract(summary, repeats=256)

    derived = summary["roles"][1]["operator_batch_energy"]["inference"]
    assert summary["operator_batch"]["all_role_operators_complete"] is False
    assert derived["derivation_valid"] is False
    assert derived["total_operations"] == 0
    assert derived["idle_subtracted_mean_energy_per_operation_uj"] is None


def test_analysis_rejects_free_repeat_divisor_without_explicit_unsafe(tmp_path):
    run_dir = _capture_dir(tmp_path)
    provenance = {
        "operator_batch_repeats": 256,
        "operator_batch_contract": "operator_batch_v1",
    }

    with pytest.raises(ValueError, match="explicit unsafe_exploratory"):
        analyze_role_capture(run_dir, provenance=provenance)

    summary = analyze_role_capture(
        run_dir,
        provenance=provenance,
        unsafe_exploratory=True,
    )
    assert summary["calibration_evidence_eligible"] is False
    assert summary["operator_batch"]["evidence_class"] == "unsafe_exploratory_cli"


def test_analysis_derives_batch_only_from_capture_bound_verified_build(tmp_path):
    profile = _verified_profile(tmp_path, repeats=256)
    run_dir = _capture_dir(tmp_path, power_profile=profile)

    summary = analyze_role_capture(run_dir)

    assert summary["calibration_evidence_eligible"] is True
    assert summary["operator_batch"]["repeats_per_burst"] == 256
    assert summary["operator_batch"]["firmware_sha256"] == profile["hex_sha256"]
    with pytest.raises(ValueError, match="repeats do not match"):
        analyze_role_capture(
            run_dir,
            provenance={
                "operator_batch_repeats": 255,
                "operator_batch_contract": "operator_batch_v1",
            },
        )
    with pytest.raises(ValueError, match="divisor does not match"):
        add_operator_batch_contract(
            summarize_role_energy(_role_words(), _metadata(), voltage_mv=3000),
            repeats=255,
            evidence=profile,
        )


def test_role_energy_cli_has_write_free_dry_run(tmp_path):
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "analyze-roles",
            str(tmp_path / "missing"),
            "--output",
            str(output),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["roles"] == list(DEFAULT_ROLE_ORDER)
    assert not output.exists()


def _capture_summary(scale: float, raw_sha: str) -> dict:
    summary = summarize_role_energy(_role_words(), _metadata(), voltage_mv=3000)
    summary["capture_status"] = "complete"
    summary["raw_sha256"] = raw_sha
    for row in summary["roles"]:
        row["mean_power_uw"] *= scale
        row["idle_subtracted_energy_uj"] *= scale
        value = row["inference_marker_energy"][
            "idle_subtracted_median_energy_per_burst_uj"
        ]
        if value is not None:
            row["inference_marker_energy"][
                "idle_subtracted_median_energy_per_burst_uj"
            ] = value * scale
    return summary


def test_role_capture_series_reports_sample_variation_and_provenance(tmp_path):
    runs = []
    for index, scale in enumerate((1.0, 1.1)):
        run = tmp_path / f"run-{index}"
        run.mkdir()
        (run / "role_energy.json").write_text(
            json.dumps(_capture_summary(scale, str(index) * 64)),
            encoding="utf-8",
        )
        runs.append(run)
    output = tmp_path / "series.json"

    summary = aggregate_role_captures(runs, output=output)

    assert summary["capture_count"] == 2
    assert summary["paper_eligible"] is False
    assert summary["raw_sha256"] == ["0" * 64, "1" * 64]
    sentinel = summary["roles"][1]
    assert sentinel["idle_subtracted_energy_uj"]["sample_sd"] > 0
    assert sentinel["inference_median_energy_per_burst_uj"]["count"] == 2
    assert output.is_file()


def test_role_capture_series_rejects_incomplete_capture(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    summary = _capture_summary(1.0, "a" * 64)
    summary["capture_status"] = "aborted"
    (run / "role_energy.json").write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="incomplete"):
        aggregate_role_captures([run])


def test_role_capture_series_aggregates_operator_energy_per_operation(tmp_path):
    runs = []
    for index in range(2):
        run = tmp_path / f"batch-{index}"
        run.mkdir()
        summary = _capture_summary(1.0 + index * 0.1, str(index) * 64)
        add_operator_batch_contract(summary, repeats=256)
        (run / "role_energy.json").write_text(json.dumps(summary), encoding="utf-8")
        runs.append(run)

    aggregate = aggregate_role_captures(runs)

    assert aggregate["operator_batch"]["repeats_per_burst"] == 256
    inference = aggregate["roles"][1][
        "operator_batch_mean_energy_per_operation_uj"
    ]["inference"]
    assert inference["count"] == 2
    assert inference["mean"] > 0
