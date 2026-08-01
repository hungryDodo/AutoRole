from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.ppk2_capture import SourceCaptureConfig, SourceCaptureResult
from autorole.hardware.ppk2_series import (
    PPK2SeriesContractError,
    PPK2SeriesShutdownError,
    SameFirmwareSeriesConfig,
    plan_same_firmware_series,
    run_same_firmware_series,
)
from autorole.hardware.power_profile_contract import load_power_profile_build_manifest


FIRMWARE_SHA256 = "a" * 64
ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, **changes) -> SameFirmwareSeriesConfig:
    values = {
        "output_dir": tmp_path / "series",
        "port": "/dev/fake-ppk2",
        "serial_number": "PPK-TEST",
        "firmware_sha256": FIRMWARE_SHA256,
        "unsafe_exploratory": True,
    }
    values.update(changes)
    return SameFirmwareSeriesConfig(**values)


def _run_index(path: Path) -> int:
    return int(path.name.rsplit("-", 1)[1])


def _capture(
    config: SourceCaptureConfig,
    events: list[tuple],
    *,
    commands: tuple[str, ...] = (
        "output_off_preflight",
        "sampling_stop_preflight",
        "sampling_start",
        "output_on",
        "output_off",
        "sampling_stop",
    ),
) -> SourceCaptureResult:
    index = _run_index(config.output_dir)
    events.append(("capture", index))
    config.output_dir.mkdir(exist_ok=False)
    raw_path = config.output_dir / "samples.raw32le"
    manifest_path = config.output_dir / "manifest.json"
    raw_path.write_bytes(b"\x00\x00\x00\x00")
    manifest_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "commands": [{"name": name} for name in commands],
                "prepower_samples": 10,
                "powered_samples": 20,
                "output_enabled_on_close": False,
                "sampling_on_close": False,
                "power_profile": config.power_profile_evidence,
            }
        ),
        encoding="utf-8",
    )
    return SourceCaptureResult(
        output_dir=config.output_dir,
        raw_path=raw_path,
        manifest_path=manifest_path,
        status="complete",
        sample_count=30,
        peak_abs_current_ua=10.0,
        calibrated_flag=True,
    )


def _analyze(
    run_dir: Path,
    events: list[tuple],
    provenances: list[dict],
    *,
    output: Path,
    role_order,
    provenance,
) -> dict:
    index = _run_index(run_dir)
    events.append(("analyze", index))
    provenances.append(dict(provenance))
    summary = {
        "capture_status": "complete",
        "raw_sha256": str(index) * 64,
        "role_order": list(role_order),
        "provenance": dict(provenance),
        "power_profile_evidence": json.loads(
            (run_dir / "manifest.json").read_text(encoding="utf-8")
        )["power_profile"],
    }
    summary["calibration_evidence_eligible"] = summary["power_profile_evidence"][
        "calibration_evidence_eligible"
    ]
    output.write_text(json.dumps(summary), encoding="utf-8")
    return summary


def _aggregate(run_dirs, events: list[tuple], *, output: Path) -> dict:
    events.append(("aggregate", tuple(_run_index(Path(path)) for path in run_dirs)))
    summary = {"capture_count": len(run_dirs)}
    output.write_text(json.dumps(summary), encoding="utf-8")
    return summary


def _metadata() -> dict[str, str]:
    fields = {"Calibrated": "1", "HW": "33591", "mode": "2", "VDD": "3000"}
    defaults = {"R": 1000.0, "GS": 0.0, "GI": 1.0, "O": 0.0, "S": 0.0, "I": 0.0, "UG": 1.0}
    for prefix, value in defaults.items():
        for index in range(5):
            fields[f"{prefix}{index}"] = str(value)
    return fields


def _analysis_ready_words() -> list[int]:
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
        value | ((index % 64) << 18) | (bits << 24)
        for index, (value, bits) in enumerate(zip(adc, digital))
    ]


def _analysis_ready_capture(
    config: SourceCaptureConfig,
    events: list[tuple],
) -> SourceCaptureResult:
    base = _capture(config, events)
    words = _analysis_ready_words()
    base.raw_path.write_bytes(b"".join(word.to_bytes(4, "little") for word in words))
    manifest = json.loads(base.manifest_path.read_text(encoding="utf-8"))
    manifest["config"] = {"voltage_mv": config.voltage_mv}
    manifest["metadata"] = _metadata()
    base.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return SourceCaptureResult(
        output_dir=base.output_dir,
        raw_path=base.raw_path,
        manifest_path=base.manifest_path,
        status=base.status,
        sample_count=len(words),
        peak_abs_current_ua=base.peak_abs_current_ua,
        calibrated_flag=base.calibrated_flag,
    )


def test_default_three_repeats_power_cycle_analyze_and_aggregate(tmp_path):
    events: list[tuple] = []
    provenances: list[dict] = []

    result = run_same_firmware_series(
        _config(tmp_path),
        capture_fn=lambda config: _capture(config, events),
        analyze_fn=lambda run_dir, **kwargs: _analyze(
            run_dir, events, provenances, **kwargs
        ),
        aggregate_fn=lambda run_dirs, **kwargs: _aggregate(run_dirs, events, **kwargs),
        force_off_fn=lambda port: events.append(("off", port)),
    )

    assert result.status == "complete"
    assert result.dry_run is False
    assert [path.name for path in result.run_dirs] == [
        "repeat-001",
        "repeat-002",
        "repeat-003",
    ]
    assert events == [
        ("off", "/dev/fake-ppk2"),
        ("capture", 1),
        ("off", "/dev/fake-ppk2"),
        ("analyze", 1),
        ("off", "/dev/fake-ppk2"),
        ("capture", 2),
        ("off", "/dev/fake-ppk2"),
        ("analyze", 2),
        ("off", "/dev/fake-ppk2"),
        ("capture", 3),
        ("off", "/dev/fake-ppk2"),
        ("analyze", 3),
        ("aggregate", (1, 2, 3)),
        ("off", "/dev/fake-ppk2"),
    ]
    assert [row["repeat_index"] for row in provenances] == [1, 2, 3]
    assert all(row["firmware_sha256"] == FIRMWARE_SHA256 for row in provenances)
    assert all(row["independent_ppk_power_cycle"] is True for row in provenances)
    assert all(row["reflash_performed"] is False for row in provenances)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["operation"] == "same_firmware_measurement_only"
    assert manifest["reflash_included"] is False
    assert [row["status"] for row in manifest["runs"]] == ["complete"] * 3
    assert all(row["power_cycle_verified"] for row in manifest["runs"])
    assert result.aggregate_path.is_file()


def test_fake_capture_integrates_with_real_analysis_and_aggregation(tmp_path):
    events: list[tuple] = []

    result = run_same_firmware_series(
        _config(tmp_path, repetitions=2, operator_batch_repeats=256),
        capture_fn=lambda config: _analysis_ready_capture(config, events),
        force_off_fn=lambda port: events.append(("off", port)),
    )

    aggregate = json.loads(result.aggregate_path.read_text(encoding="utf-8"))
    assert aggregate["capture_count"] == 2
    assert aggregate["role_order"] == ["sleep", "sentinel", "scout", "relay", "reporter"]
    assert aggregate["operator_batch"]["repeats_per_burst"] == 256
    assert aggregate["calibration_evidence_eligible"] is False
    assert len(aggregate["raw_sha256"]) == 2
    for index, run_dir in enumerate(result.run_dirs, 1):
        analysis = json.loads((run_dir / "role_energy.json").read_text(encoding="utf-8"))
        assert analysis["capture_status"] == "complete"
        assert analysis["provenance"]["repeat_index"] == index
        assert analysis["provenance"]["firmware_sha256"] == FIRMWARE_SHA256


def test_dry_run_is_write_free_and_never_calls_backends(tmp_path):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("dry-run called a backend")

    config = _config(tmp_path, dry_run=True)
    plan = plan_same_firmware_series(config)
    result = run_same_firmware_series(
        config,
        capture_fn=forbidden,
        analyze_fn=forbidden,
        aggregate_fn=forbidden,
        force_off_fn=forbidden,
    )

    assert plan["plan_is_write_free"] is True
    assert plan["reflash_included"] is False
    assert plan["repetitions"] == 3
    assert plan["power_cycle_contract"] == [
        "output_off_preflight",
        "output_on",
        "output_off",
    ]
    assert result.status == "planned"
    assert result.manifest_path is None
    assert result.aggregate_path is None
    assert calls == []
    assert not config.output_dir.exists()


def test_capture_series_cli_dry_run_defaults_to_three_without_device_access(tmp_path):
    output = tmp_path / "cli-series"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "capture-series",
            "--port",
            "/dev/fake-ppk2",
            "--serial",
            "PPK-TEST",
            "--out",
            str(output),
            "--firmware-sha256",
            FIRMWARE_SHA256,
            "--powered-seconds",
            "153",
            "--operator-batch-repeats",
            "256",
            "--unsafe-exploratory",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["repetitions"] == 3
    assert payload["reflash_included"] is False
    assert payload["operator_batch_repeats"] == 256
    assert payload["calibration_evidence_eligible"] is False
    assert payload["power_profile"]["evidence_class"] == "unsafe_exploratory_cli"
    assert not output.exists()


def test_analysis_failure_aborts_remaining_repeats_and_immediately_forces_off(tmp_path):
    events: list[tuple] = []
    provenances: list[dict] = []

    def analyze(run_dir, **kwargs):
        index = _run_index(run_dir)
        events.append(("analyze", index))
        if index == 2:
            raise RuntimeError("synthetic analysis failure")
        provenances.append(dict(kwargs["provenance"]))
        summary = {
            "capture_status": "complete",
            "raw_sha256": str(index) * 64,
            "provenance": dict(kwargs["provenance"]),
            "power_profile_evidence": json.loads(
                (run_dir / "manifest.json").read_text(encoding="utf-8")
            )["power_profile"],
        }
        summary["calibration_evidence_eligible"] = summary[
            "power_profile_evidence"
        ]["calibration_evidence_eligible"]
        kwargs["output"].write_text(json.dumps(summary), encoding="utf-8")
        return summary

    config = _config(tmp_path)
    with pytest.raises(RuntimeError, match="synthetic analysis failure"):
        run_same_firmware_series(
            config,
            capture_fn=lambda capture_config: _capture(capture_config, events),
            analyze_fn=analyze,
            aggregate_fn=lambda run_dirs, **kwargs: _aggregate(run_dirs, events, **kwargs),
            force_off_fn=lambda port: events.append(("off", port)),
        )

    assert events[-2:] == [("analyze", 2), ("off", "/dev/fake-ppk2")]
    assert ("capture", 3) not in events
    assert not any(event[0] == "aggregate" for event in events)
    manifest = json.loads(
        (config.output_dir / "series_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "aborted"
    assert manifest["failed_stage"] == "repeat_002_analysis"
    assert manifest["runs"][1]["status"] == "aborted"


def test_missing_power_cycle_evidence_fails_closed_and_forces_off(tmp_path):
    events: list[tuple] = []

    def incomplete_capture(config):
        return _capture(
            config,
            events,
            commands=("output_off_preflight", "output_on", "sampling_stop"),
        )

    config = _config(tmp_path, repetitions=1)
    with pytest.raises(PPK2SeriesContractError, match="OFF/ON/OFF"):
        run_same_firmware_series(
            config,
            capture_fn=incomplete_capture,
            analyze_fn=lambda *args, **kwargs: pytest.fail("analysis must not run"),
            aggregate_fn=lambda *args, **kwargs: pytest.fail("aggregate must not run"),
            force_off_fn=lambda port: events.append(("off", port)),
        )

    assert events == [
        ("off", "/dev/fake-ppk2"),
        ("capture", 1),
        ("off", "/dev/fake-ppk2"),
        ("off", "/dev/fake-ppk2"),
    ]
    manifest = json.loads(
        (config.output_dir / "series_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["failed_stage"] == "repeat_001_capture_contract"


def test_existing_output_directory_is_rejected_before_device_access(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    calls = []

    with pytest.raises(FileExistsError, match="already exists"):
        run_same_firmware_series(
            _config(tmp_path, output_dir=output),
            force_off_fn=lambda port: calls.append(port),
        )

    assert calls == []


def test_primary_failure_and_failed_emergency_off_are_both_reported(tmp_path):
    attempts = []

    def failing_off(port):
        attempts.append(port)
        raise OSError("cannot send output-off")

    config = _config(tmp_path, repetitions=1)
    with pytest.raises(PPK2SeriesShutdownError, match="emergency PPK2 output-OFF"):
        run_same_firmware_series(config, force_off_fn=failing_off)

    assert attempts == ["/dev/fake-ppk2", "/dev/fake-ppk2"]
    manifest = json.loads(
        (config.output_dir / "series_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "aborted"
    assert manifest["emergency_off_error"]["type"] == "OSError"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"firmware_sha256": "unknown"}, "64 hexadecimal"),
        ({"repetitions": 0}, "between 1 and 100"),
        ({"prepower_seconds": 0}, "powered-off baseline"),
    ],
)
def test_invalid_series_contract_is_rejected(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        plan_same_firmware_series(_config(tmp_path, **changes))


def _verified_profile(tmp_path: Path, repeats: int = 256) -> dict[str, object]:
    build_dir = tmp_path / "build"
    (build_dir / "zephyr").mkdir(parents=True)
    hex_path = build_dir / "zephyr/zephyr.hex"
    hex_path.write_bytes(b":020000040000FA\n:00000001FF\n")
    digest = hashlib.sha256(hex_path.read_bytes()).hexdigest()
    manifest = {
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
    manifest_path = build_dir / "power_profile_build_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return load_power_profile_build_manifest(manifest_path)


def test_verified_build_manifest_is_the_series_batch_source(tmp_path):
    profile = _verified_profile(tmp_path)
    config = _config(
        tmp_path,
        firmware_sha256=profile["firmware_sha256"],
        power_profile_evidence=profile,
        unsafe_exploratory=False,
        operator_batch_repeats=None,
        dry_run=True,
    )

    plan = plan_same_firmware_series(config)

    assert plan["operator_batch_repeats"] == 256
    assert plan["operator_batch_contract"] == "operator_batch_v1"
    assert plan["calibration_evidence_eligible"] is True
    assert plan["power_profile"]["hex_sha256"] == profile["hex_sha256"]


def test_series_rejects_unverified_or_mismatched_batch_contract(tmp_path):
    with pytest.raises(ValueError, match="explicit unsafe_exploratory"):
        plan_same_firmware_series(_config(tmp_path, unsafe_exploratory=False))

    profile = _verified_profile(tmp_path, repeats=256)
    with pytest.raises(ValueError, match="does not match the verified build manifest"):
        plan_same_firmware_series(
            _config(
                tmp_path,
                output_dir=tmp_path / "mismatch-series",
                firmware_sha256=profile["firmware_sha256"],
                power_profile_evidence=profile,
                unsafe_exploratory=False,
                operator_batch_repeats=255,
            )
        )
