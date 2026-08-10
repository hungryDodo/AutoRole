from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.ppk2 import GET_METADATA, discover_ppk2, parse_metadata, read_metadata
from autorole.hardware.ppk2_calibration import PPK2Calibration
from autorole.hardware.ppk2_capture import (
    AVERAGE_START,
    AVERAGE_STOP,
    DEVICE_OUTPUT_OFF,
    DEVICE_OUTPUT_ON,
    PPK2OvercurrentError,
    SourceCaptureConfig,
    capture_source_meter,
    regulator_command,
)
from autorole.hardware.ppk2_trace import (
    summarize_ppk2_markers,
    summarize_ppk2_probe_markers,
    summarize_ppk2_raw,
    unpack_ppk2_words,
)


ROOT = Path(__file__).resolve().parents[1]


class FakeSerial:
    def __init__(self, *args, **kwargs):
        self.payload = bytearray(b"Calibrated: 1\nVDD: 3300\nHW: 33591\nEND\n")
        self.writes: list[bytes] = []
        self.closed = False

    @property
    def in_waiting(self) -> int:
        return len(self.payload)

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        return len(data)

    def read(self, size: int = 1) -> bytes:
        chunk = bytes(self.payload[:size])
        del self.payload[:size]
        return chunk

    def close(self) -> None:
        self.closed = True


def test_discover_ppk2_uses_stable_serial_and_interfaces(tmp_path):
    by_id = tmp_path / "by-id"
    devices = tmp_path / "devices"
    by_id.mkdir()
    devices.mkdir()
    for interface, tty in (("01", "ttyACM10"), ("03", "ttyACM11")):
        target = devices / tty
        target.touch()
        (by_id / f"usb-Nordic_Semiconductor_PPK2_TEST123-if{interface}").symlink_to(target)

    records = discover_ppk2(by_id)

    assert len(records) == 1
    assert records[0].serial_number == "TEST123"
    assert records[0].primary_port.endswith("ttyACM10")
    assert records[0].auxiliary_port is not None
    assert records[0].auxiliary_port.endswith("ttyACM11")


def test_metadata_request_is_bounded_and_read_only():
    instances: list[FakeSerial] = []

    def factory(*args, **kwargs):
        instance = FakeSerial(*args, **kwargs)
        instances.append(instance)
        return instance

    fields = read_metadata("/dev/fake", serial_factory=factory)

    assert fields == {"Calibrated": "1", "VDD": "3300", "HW": "33591"}
    assert instances[0].writes == [GET_METADATA]
    assert instances[0].closed


def test_metadata_parser_rejects_incomplete_response():
    with pytest.raises(ValueError, match="did not contain END"):
        parse_metadata("VDD: 3300\n")


def test_metadata_cli_has_hardware_free_dry_run():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "metadata",
            "--port",
            "/dev/fake",
            "--serial",
            "TEST123",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["operation"] == "read_only_metadata"


def _word(adc: int, value_range: int, counter: int, digital: int) -> int:
    return adc | (value_range << 14) | (counter << 18) | (digital << 24)


def test_raw_word_decoder_preserves_fields_and_counter_continuity():
    words = [
        _word(10, 1, 62, 0b00000001),
        _word(11, 2, 63, 0b00000101),
        _word(12, 2, 0, 0b00000100),
    ]
    raw = b"".join(word.to_bytes(4, "little") for word in words)

    adc, ranges, counters, digital = unpack_ppk2_words(raw)
    summary = summarize_ppk2_raw(raw)

    assert adc.tolist() == [10, 11, 12]
    assert ranges.tolist() == [1, 2, 2]
    assert counters.tolist() == [62, 63, 0]
    assert digital[:, 0].tolist() == [1, 1, 0]
    assert digital[:, 2].tolist() == [0, 1, 1]
    assert summary.counter_gap_count == 0
    assert summary.valid


def test_raw_trace_rejects_counter_gap_and_partial_word():
    raw = b"".join(
        word.to_bytes(4, "little")
        for word in (_word(1, 0, 8, 0), _word(2, 0, 10, 0))
    )

    summary = summarize_ppk2_raw(raw)

    assert summary.counter_gap_word_indices == (1,)
    assert not summary.valid
    with pytest.raises(ValueError, match="not divisible by four"):
        summarize_ppk2_raw(raw + b"\x00")


def test_raw_trace_rejects_invalid_range_and_adc_saturation():
    invalid_range = _word(1, 5, 0, 0).to_bytes(4, "little")
    saturated = _word((1 << 14) - 1, 0, 0, 0).to_bytes(4, "little")

    range_summary = summarize_ppk2_raw(invalid_range)
    saturation_summary = summarize_ppk2_raw(saturated)

    assert range_summary.invalid_range_sample_count == 1
    assert not range_summary.valid
    assert saturation_summary.saturated_adc_sample_count == 1
    assert not saturation_summary.valid


def test_marker_contract_accepts_complete_gate_and_four_pulse_preamble():
    digital = [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1 << 0] * 50)
    digital.extend([0] * 20)
    words = [_word(10, 1, index % 64, bits) for index, bits in enumerate(digital)]

    markers = summarize_ppk2_markers(words)

    assert markers.preamble_high_pulse_widths == (100, 100, 100, 100)
    assert markers.preamble_low_gap_widths == (100, 100, 100)
    assert markers.valid


def test_marker_contract_allows_short_exact_work_interval():
    digital = [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1 << 0] * 20)
    digital.extend([(1 << 0) | (1 << 1)] * 3)
    digital.extend([1 << 0] * 20)
    digital.extend([0] * 20)
    words = [_word(10, 1, index % 64, bits) for index, bits in enumerate(digital)]

    markers = summarize_ppk2_markers(words)

    assert markers.short_high_pulse_count == 0
    assert markers.valid


def test_marker_contract_rejects_short_role_boundary_pulse():
    digital = [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1 << 0] * 20)
    digital.extend([(1 << 0) | (1 << 5)] * 3)
    digital.extend([1 << 0] * 20)
    digital.extend([0] * 20)
    words = [_word(10, 1, index % 64, bits) for index, bits in enumerate(digital)]

    markers = summarize_ppk2_markers(words)

    assert markers.short_high_pulse_count == 1
    assert not markers.valid


def test_verify_cli_can_require_marker_framing(tmp_path):
    digital = [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1] * 50)
    digital.extend([0] * 20)
    raw = tmp_path / "samples.raw32le"
    raw.write_bytes(
        b"".join(
            _word(10, 1, index % 64, bits).to_bytes(4, "little")
            for index, bits in enumerate(digital)
        )
    )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "verify",
            str(raw),
            "--require-markers",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["marker_mode"] == "full"
    assert payload["markers"]["valid"] is True
    assert payload["valid"] is True


def test_marker_contract_rejects_missing_preamble_and_open_gate():
    words = [_word(10, 1, index % 64, 1) for index in range(50)]

    markers = summarize_ppk2_markers(words)

    assert not markers.trial_gate_starts_low
    assert not markers.trial_gate_ends_low
    assert not markers.valid


def test_probe_marker_contract_accepts_complete_preamble_and_open_gate():
    digital = [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1] * 500)
    words = [_word(10, 1, index % 64, bits) for index, bits in enumerate(digital)]

    markers = summarize_ppk2_probe_markers(words)

    assert markers.trial_gate_rise_count == 1
    assert markers.trial_gate_fall_count == 0
    assert markers.preamble_high_pulse_widths == (100, 100, 100, 100)
    assert markers.valid


def test_full_marker_contract_records_undefined_unpowered_prefix():
    digital = [1] * 200 + [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1] * 500)
    digital.extend([0] * 20)
    words = [_word(10, 1, index % 64, bits) for index, bits in enumerate(digital)]

    markers = summarize_ppk2_markers(words)

    assert markers.ignored_prefix_gate_run_count == 1
    assert markers.ignored_framed_prefix_gate_run_count == 0
    assert markers.ignored_nonprefix_gate_run_count == 0
    assert markers.trial_gate_start_index == 1020
    assert markers.valid


def test_full_marker_contract_selects_latest_framed_gate_after_service_prefix():
    def framed_gate(length: int) -> list[int]:
        result = [0] * 20
        for _ in range(4):
            result.extend([1 << 7] * 100)
            result.extend([0] * 100)
        result.extend([1] * length)
        result.extend([0] * 20)
        return result

    digital = framed_gate(500) + framed_gate(700)
    words = [_word(10, 1, index % 64, bits) for index, bits in enumerate(digital)]

    markers = summarize_ppk2_markers(words)

    assert markers.ignored_prefix_gate_run_count == 1
    assert markers.ignored_framed_prefix_gate_run_count == 1
    assert markers.ignored_nonprefix_gate_run_count == 0
    assert markers.trial_gate_start_index == 2160
    assert markers.valid


def _calibration_metadata(resistance: float = 1000.0) -> dict[str, str]:
    fields = {"Calibrated": "1", "HW": "33591", "mode": "2", "VDD": "3000"}
    defaults = {
        "R": resistance,
        "GS": 0.0,
        "GI": 1.0,
        "O": 0.0,
        "S": 0.0,
        "I": 0.0,
        "UG": 1.0,
    }
    for prefix, value in defaults.items():
        for index in range(5):
            fields[f"{prefix}{index}"] = str(value)
    return fields


def _metadata_payload(resistance: float = 1000.0) -> bytes:
    fields = _calibration_metadata(resistance)
    return ("\n".join(f"{key}: {value}" for key, value in fields.items()) + "\nEND\n").encode()


class FakeCaptureSerial:
    resistance = 1000.0
    instances: list["FakeCaptureSerial"] = []

    def __init__(self, *args, **kwargs):
        self.payload = bytearray()
        self.writes: list[bytes] = []
        self.sampling = False
        self.output_on = False
        self.counter = 0
        self.closed = False
        type(self).instances.append(self)

    @property
    def in_waiting(self) -> int:
        if self.payload:
            return len(self.payload)
        return 4096 if self.sampling else 0

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        if data == GET_METADATA:
            self.payload.extend(_metadata_payload(type(self).resistance))
        elif data == AVERAGE_START:
            self.sampling = True
        elif data == AVERAGE_STOP:
            self.sampling = False
        elif data == DEVICE_OUTPUT_ON:
            self.output_on = True
        elif data == DEVICE_OUTPUT_OFF:
            self.output_on = False
        return len(data)

    def read(self, size: int = 1) -> bytes:
        if self.payload:
            chunk = bytes(self.payload[:size])
            del self.payload[:size]
            return chunk
        if not self.sampling:
            return b""
        words = []
        for _ in range(max(1, size // 4)):
            words.append(_word(10, 0, self.counter, int(self.output_on)))
            self.counter = (self.counter + 1) % 64
        return b"".join(word.to_bytes(4, "little") for word in words)

    def reset_input_buffer(self) -> None:
        self.payload.clear()

    def close(self) -> None:
        self.closed = True


def test_calibration_conversion_uses_range_metadata_and_adc_scaling():
    calibration = PPK2Calibration.from_metadata(_calibration_metadata(resistance=1000.0))
    words = [_word(10, 0, 0, 0), _word(20, 0, 1, 0)]

    current = calibration.current_ua(words, voltage_mv=3000)

    assert current[0] == pytest.approx(0.439453125)
    assert current[1] == pytest.approx(0.87890625)
    assert calibration.calibrated_flag


def test_source_capture_is_bounded_and_always_shuts_down(tmp_path):
    FakeCaptureSerial.instances.clear()
    config = SourceCaptureConfig(
        port="/dev/fake",
        serial_number="TEST123",
        output_dir=tmp_path / "capture",
        prepower_seconds=4 / 100_000,
        powered_seconds=8 / 100_000,
        postpower_seconds=4 / 100_000,
        read_chunk_bytes=4,
    )

    result = capture_source_meter(config, serial_factory=FakeCaptureSerial)

    device = FakeCaptureSerial.instances[0]
    manifest = json.loads(result.manifest_path.read_text())
    assert result.status == "complete"
    assert result.sample_count == 16
    assert manifest["raw_integrity"]["valid"] is True
    assert manifest["output_enabled_on_close"] is False
    assert manifest["sampling_on_close"] is False
    assert manifest["max_overcurrent_consecutive_samples"] == 0
    assert manifest["software_current_limit_triggered"] is False
    assert device.writes[-2:] == [DEVICE_OUTPUT_OFF, AVERAGE_STOP]
    assert not device.output_on
    assert not device.sampling
    assert device.closed


def test_source_capture_overcurrent_aborts_and_still_shuts_down(tmp_path):
    class HighCurrentSerial(FakeCaptureSerial):
        resistance = 0.001
        instances = []

    config = SourceCaptureConfig(
        port="/dev/fake",
        serial_number="TEST123",
        output_dir=tmp_path / "overcurrent",
        prepower_seconds=0,
        powered_seconds=8 / 100_000,
        postpower_seconds=0,
        current_limit_ma=1.0,
        overcurrent_samples=2,
        read_chunk_bytes=4,
    )

    with pytest.raises(PPK2OvercurrentError, match="exceeded"):
        capture_source_meter(config, serial_factory=HighCurrentSerial)

    device = HighCurrentSerial.instances[0]
    manifest = json.loads((tmp_path / "overcurrent/manifest.json").read_text())
    assert manifest["status"] == "aborted"
    assert manifest["error"]["type"] == "PPK2OvercurrentError"
    assert manifest["max_overcurrent_consecutive_samples"] == 2
    assert manifest["software_current_limit_triggered"] is True
    assert device.writes[-2:] == [DEVICE_OUTPUT_OFF, AVERAGE_STOP]
    assert not device.output_on
    assert device.closed


def test_source_capture_cli_dry_run_never_touches_output(tmp_path):
    output = tmp_path / "capture"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "capture-source",
            "--port",
            "/dev/fake",
            "--serial",
            "TEST123",
            "--out",
            str(output),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["shutdown_guarantee"].endswith("in_finally")
    assert not output.exists()


def test_source_capture_cli_requires_explicit_wiring_confirmation(tmp_path):
    output = tmp_path / "capture"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "capture-source",
            "--port",
            "/dev/fake",
            "--serial",
            "TEST123",
            "--out",
            str(output),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "--confirm-source-meter-wiring" in result.stderr
    assert not output.exists()


def test_regulator_command_and_source_voltage_bounds():
    assert regulator_command(3000) == bytes((0x0D, 0x0B, 0xB8))
    with pytest.raises(ValueError, match="1700 and 3600"):
        SourceCaptureConfig(
            port="/dev/fake",
            serial_number=None,
            output_dir=Path("unused"),
            voltage_mv=5000,
        ).validate()
