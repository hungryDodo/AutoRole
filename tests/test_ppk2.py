from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.hardware.ppk2 import GET_METADATA, discover_ppk2, parse_metadata, read_metadata
from autorole.hardware.ppk2_trace import (
    summarize_ppk2_markers,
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
    assert payload["marker_framing_required"] is True
    assert payload["markers"]["valid"] is True
    assert payload["valid"] is True


def test_marker_contract_rejects_missing_preamble_and_open_gate():
    words = [_word(10, 1, index % 64, 1) for index in range(50)]

    markers = summarize_ppk2_markers(words)

    assert not markers.trial_gate_starts_low
    assert not markers.trial_gate_ends_low
    assert not markers.valid
