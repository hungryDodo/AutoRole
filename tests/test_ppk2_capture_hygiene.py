from __future__ import annotations

import json

from autorole.hardware.ppk2 import GET_METADATA
from autorole.hardware.ppk2_capture import (
    AVERAGE_START,
    AVERAGE_STOP,
    DEVICE_OUTPUT_OFF,
    SourceCaptureConfig,
    capture_source_meter,
)


def _metadata() -> bytes:
    fields = {"Calibrated": "1", "HW": "33591", "VDD": "3000", "mode": "2"}
    for prefix, value in {
        "R": 1000.0,
        "GS": 0.0,
        "GI": 1.0,
        "O": 0.0,
        "S": 0.0,
        "I": 0.0,
        "UG": 1.0,
    }.items():
        for index in range(5):
            fields[f"{prefix}{index}"] = str(value)
    return ("\n".join(f"{key}: {value}" for key, value in fields.items()) + "\nEND\n").encode()


def _word(counter: int) -> bytes:
    value = 10 | ((counter % 64) << 18)
    return value.to_bytes(4, "little")


class DelayedStaleSerial:
    instance: "DelayedStaleSerial | None" = None

    def __init__(self, *args, **kwargs):
        type(self).instance = self
        self.payload = bytearray()
        self.writes: list[bytes] = []
        self.sampling = False
        self.closed = False
        self.counter = 0
        self.polls_after_reset = 0
        self.release_stale = False

    @property
    def in_waiting(self) -> int:
        if self.release_stale and self.polls_after_reset == 3:
            self.payload.extend(b"\x00\x01:\x02" * 4)
        if self.release_stale:
            self.polls_after_reset += 1
        if self.payload:
            return len(self.payload)
        return 4 if self.sampling else 0

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        if data == GET_METADATA:
            self.payload.extend(_metadata())
        elif data == AVERAGE_START:
            self.sampling = True
        elif data == AVERAGE_STOP:
            self.sampling = False
        elif data == DEVICE_OUTPUT_OFF:
            pass
        return len(data)

    def read(self, size: int = 1) -> bytes:
        if self.payload:
            chunk = bytes(self.payload[:size])
            del self.payload[:size]
            return chunk
        if not self.sampling:
            return b""
        word = _word(self.counter)
        self.counter += 1
        return word

    def reset_input_buffer(self) -> None:
        self.payload.clear()
        self.release_stale = True
        self.polls_after_reset = 0

    def close(self) -> None:
        self.closed = True


def test_capture_drains_delayed_binary_stream_before_metadata(tmp_path):
    output_enabled_events: list[str] = []
    result = capture_source_meter(
        SourceCaptureConfig(
            port="/dev/fake",
            serial_number="TEST",
            output_dir=tmp_path / "capture",
            prepower_seconds=1 / 100_000,
            powered_seconds=1 / 100_000,
            postpower_seconds=1 / 100_000,
            read_chunk_bytes=4,
        ),
        serial_factory=DelayedStaleSerial,
        on_output_enabled=lambda: output_enabled_events.append("on"),
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["preflight_discarded_bytes"] == 16
    assert set(manifest["metadata"]) == {
        "Calibrated", "HW", "VDD", "mode",
        *(f"{prefix}{index}" for prefix in ("R", "GS", "GI", "O", "S", "I", "UG") for index in range(5)),
    }
    assert manifest["raw_integrity"]["valid"] is True
    assert manifest["power_profile"]["evidence_class"] == "unbound_capture"
    assert manifest["power_profile"]["calibration_evidence_eligible"] is False
    assert DelayedStaleSerial.instance is not None
    assert DelayedStaleSerial.instance.closed
    assert output_enabled_events == ["on"]
