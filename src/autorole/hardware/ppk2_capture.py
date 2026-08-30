"""Bounded PPK2 Source Meter acquisition with fail-safe DUT shutdown."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Callable, Mapping, Protocol

import numpy as np
import serial

from autorole.hardware.ppk2 import GET_METADATA, MAX_METADATA_BYTES, parse_metadata
from autorole.hardware.ppk2_calibration import PPK2Calibration
from autorole.hardware.power_profile_contract import validate_power_profile_binding
from autorole.hardware.ppk2_trace import SAMPLE_RATE_HZ, summarize_ppk2_raw_file


AVERAGE_START = b"\x06"
AVERAGE_STOP = b"\x07"
DEVICE_OUTPUT_OFF = b"\x0c\x00"
DEVICE_OUTPUT_ON = b"\x0c\x01"
SOURCE_METER_MODE = b"\x11\x02"


class _CapturePort(Protocol):
    in_waiting: int

    def read(self, size: int = 1) -> bytes: ...

    def write(self, data: bytes) -> int: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class SourceCaptureConfig:
    port: str
    serial_number: str | None
    output_dir: Path
    voltage_mv: int = 3000
    prepower_seconds: float = 0.25
    powered_seconds: float = 2.0
    postpower_seconds: float = 0.25
    current_limit_ma: float = 50.0
    overcurrent_samples: int = 100
    read_chunk_bytes: int = 4096
    timeout_slack_seconds: float = 3.0
    power_profile_evidence: Mapping[str, object] | None = None

    def validate(self) -> None:
        if not 1700 <= self.voltage_mv <= 3600:
            raise ValueError("DUT Source Meter voltage must be between 1700 and 3600 mV")
        if self.prepower_seconds < 0 or self.postpower_seconds < 0:
            raise ValueError("pre/post power durations must be non-negative")
        if not 0 < self.powered_seconds <= 180:
            raise ValueError("powered duration must be in (0, 180] seconds")
        if not 0 < self.current_limit_ma <= 100:
            raise ValueError("software current limit must be in (0, 100] mA")
        if not 1 <= self.overcurrent_samples <= SAMPLE_RATE_HZ:
            raise ValueError("overcurrent_samples must be between 1 and one second")
        if self.read_chunk_bytes < 4 or self.read_chunk_bytes % 4:
            raise ValueError("read_chunk_bytes must be a positive multiple of four")
        if self.timeout_slack_seconds <= 0:
            raise ValueError("timeout_slack_seconds must be positive")
        validate_power_profile_binding(self.power_profile_evidence, verify_files=True)


@dataclass(frozen=True)
class SourceCaptureResult:
    output_dir: Path
    raw_path: Path
    manifest_path: Path
    status: str
    sample_count: int
    peak_abs_current_ua: float
    calibrated_flag: bool


class PPK2OvercurrentError(RuntimeError):
    pass


def regulator_command(voltage_mv: int) -> bytes:
    if not 800 <= voltage_mv <= 5000:
        raise ValueError("PPK2 regulator voltage must be between 800 and 5000 mV")
    return bytes((0x0D, voltage_mv >> 8, voltage_mv & 0xFF))


def _read_metadata(port: _CapturePort, timeout_s: float) -> dict[str, str]:
    port.write(GET_METADATA)
    payload = bytearray()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        chunk = port.read(max(1, min(int(port.in_waiting), 4096)))
        if not chunk:
            continue
        payload.extend(chunk)
        if len(payload) > MAX_METADATA_BYTES:
            raise ValueError("PPK2 metadata response exceeded safety bound")
        if b"\nEND" in payload or payload.rstrip().endswith(b"END"):
            return parse_metadata(bytes(payload))
    raise TimeoutError(f"PPK2 metadata timed out after {timeout_s:.2f}s")


def _reset_input(port: _CapturePort) -> None:
    reset = getattr(port, "reset_input_buffer", None)
    if reset is not None:
        reset()


def _drain_until_quiet(
    port: _CapturePort,
    *,
    quiet_seconds: float = 0.15,
    timeout_seconds: float = 1.0,
) -> int:
    """Discard a stopped sample stream until no delayed USB bytes arrive for a quiet window."""
    if quiet_seconds <= 0 or timeout_seconds <= quiet_seconds:
        raise ValueError("PPK2 drain timeout must be greater than a positive quiet window")
    started = time.monotonic()
    quiet_started = started
    discarded = 0
    while True:
        now = time.monotonic()
        if now - started >= timeout_seconds:
            raise TimeoutError("PPK2 input stream did not become quiet after sampling stop")
        waiting = max(0, int(port.in_waiting))
        if waiting:
            chunk = port.read(min(waiting, 4096))
            if chunk:
                discarded += len(chunk)
                quiet_started = time.monotonic()
                continue
        if now - quiet_started >= quiet_seconds:
            return discarded
        time.sleep(0.002)


def force_output_off(
    port_name: str,
    serial_factory: Callable[..., _CapturePort] = serial.Serial,
) -> None:
    """Best-effort explicit DUT-off command for the flash/measure handoff."""
    port = serial_factory(port_name, baudrate=115200, timeout=0.05, write_timeout=0.5)
    try:
        port.write(DEVICE_OUTPUT_OFF)
        port.write(AVERAGE_STOP)
    finally:
        port.close()


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def capture_source_meter(
    config: SourceCaptureConfig,
    serial_factory: Callable[..., _CapturePort] = serial.Serial,
    on_output_enabled: Callable[[], None] | None = None,
) -> SourceCaptureResult:
    """Capture raw samples and always issue DUT-off/stop before closing the port."""
    config.validate()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_path = output_dir / "samples.raw32le"
    manifest_path = output_dir / "manifest.json"
    power_profile = validate_power_profile_binding(
        config.power_profile_evidence, verify_files=True
    )
    config_payload = asdict(config)
    config_payload.pop("power_profile_evidence", None)
    manifest: dict = {
        "schema": "autorole.ppk2-source-capture",
        "schema_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": {**config_payload, "output_dir": str(output_dir)},
        "power_profile": power_profile,
        "status": "initializing",
        "commands": [],
        "paper_eligible": False,
    }
    port: _CapturePort | None = None
    sample_count = 0
    peak_abs_current_ua = 0.0
    max_overcurrent_consecutive_samples = 0
    calibrated_flag = False
    pending = bytearray()
    raw_file = raw_path.open("xb")
    output_enabled = False
    sampling = False

    def send(name: str, command: bytes) -> None:
        if port is None:
            raise RuntimeError("PPK2 port is not open")
        written = port.write(command)
        if written != len(command):
            raise OSError(f"short PPK2 write for {name}: {written}/{len(command)}")
        manifest["commands"].append(
            {"name": name, "hex": command.hex(), "stream_sample_index": sample_count}
        )

    try:
        port = serial_factory(
            config.port, baudrate=115200, timeout=0.02, write_timeout=0.5
        )
        send("output_off_preflight", DEVICE_OUTPUT_OFF)
        send("sampling_stop_preflight", AVERAGE_STOP)
        _reset_input(port)
        manifest["preflight_discarded_bytes"] = _drain_until_quiet(port)
        metadata = _read_metadata(port, timeout_s=1.5)
        calibration = PPK2Calibration.from_metadata(metadata)
        calibrated_flag = calibration.calibrated_flag
        manifest["metadata"] = metadata
        manifest["calibrated_flag"] = calibrated_flag

        send("source_meter_mode", SOURCE_METER_MODE)
        send("regulator_voltage", regulator_command(config.voltage_mv))
        send("sampling_start", AVERAGE_START)
        sampling = True
        manifest["status"] = "sampling"

        consecutive_overcurrent = 0

        def capture_samples(target_samples: int, monitor_current: bool) -> int:
            nonlocal consecutive_overcurrent, max_overcurrent_consecutive_samples
            nonlocal peak_abs_current_ua, sample_count, pending
            phase_start = sample_count
            deadline = time.monotonic() + target_samples / SAMPLE_RATE_HZ + config.timeout_slack_seconds
            while sample_count - phase_start < target_samples:
                if time.monotonic() >= deadline:
                    raise TimeoutError("PPK2 sample stream did not reach the requested bounded count")
                requested = max(1, min(int(port.in_waiting), config.read_chunk_bytes))
                chunk = port.read(requested)
                if not chunk:
                    continue
                pending.extend(chunk)
                complete_bytes = len(pending) - (len(pending) % 4)
                if complete_bytes == 0:
                    continue
                complete = bytes(pending[:complete_bytes])
                del pending[:complete_bytes]
                raw_file.write(complete)
                words = np.frombuffer(complete, dtype="<u4")
                sample_count += int(words.size)

                if monitor_current:
                    current_ua = calibration.current_ua(words, config.voltage_mv)
                    if current_ua.size:
                        peak_abs_current_ua = max(
                            peak_abs_current_ua, float(np.max(np.abs(current_ua)))
                        )
                    for over_limit in np.abs(current_ua) > config.current_limit_ma * 1000.0:
                        consecutive_overcurrent = consecutive_overcurrent + 1 if over_limit else 0
                        max_overcurrent_consecutive_samples = max(
                            max_overcurrent_consecutive_samples, consecutive_overcurrent
                        )
                        if consecutive_overcurrent >= config.overcurrent_samples:
                            raise PPK2OvercurrentError(
                                f"DUT exceeded {config.current_limit_ma:.3f} mA for "
                                f"{config.overcurrent_samples} consecutive samples"
                            )
            return sample_count - phase_start

        manifest["prepower_samples"] = capture_samples(
            round(config.prepower_seconds * SAMPLE_RATE_HZ), monitor_current=False
        )
        send("output_on", DEVICE_OUTPUT_ON)
        output_enabled = True
        if on_output_enabled is not None:
            on_output_enabled()
        manifest["powered_samples"] = capture_samples(
            round(config.powered_seconds * SAMPLE_RATE_HZ), monitor_current=True
        )
        send("output_off", DEVICE_OUTPUT_OFF)
        output_enabled = False
        manifest["postpower_samples"] = capture_samples(
            round(config.postpower_seconds * SAMPLE_RATE_HZ), monitor_current=False
        )
        send("sampling_stop", AVERAGE_STOP)
        sampling = False
        if pending:
            raise ValueError("PPK2 stream ended with a partial raw word")
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "aborted"
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        if port is not None:
            try:
                port.write(DEVICE_OUTPUT_OFF)
                output_enabled = False
            except Exception as exc:
                manifest["shutdown_output_error"] = str(exc)
            try:
                port.write(AVERAGE_STOP)
                sampling = False
            except Exception as exc:
                manifest["shutdown_sampling_error"] = str(exc)
            port.close()
        raw_file.flush()
        raw_file.close()
        manifest.update(
            {
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "sample_count": sample_count,
                "raw_bytes": raw_path.stat().st_size,
                "peak_abs_current_ua_provisional": peak_abs_current_ua,
                "max_overcurrent_consecutive_samples": max_overcurrent_consecutive_samples,
                "software_current_limit_triggered": (
                    manifest.get("error", {}).get("type") == "PPK2OvercurrentError"
                ),
                "output_enabled_on_close": output_enabled,
                "sampling_on_close": sampling,
            }
        )
        if sample_count:
            try:
                manifest["raw_integrity"] = summarize_ppk2_raw_file(raw_path).as_dict()
            except ValueError as exc:
                manifest["raw_integrity_error"] = str(exc)
        _atomic_json(manifest_path, manifest)

    return SourceCaptureResult(
        output_dir=output_dir,
        raw_path=raw_path,
        manifest_path=manifest_path,
        status=str(manifest["status"]),
        sample_count=sample_count,
        peak_abs_current_ua=peak_abs_current_ua,
        calibrated_flag=calibrated_flag,
    )


__all__ = [
    "AVERAGE_START",
    "AVERAGE_STOP",
    "DEVICE_OUTPUT_OFF",
    "DEVICE_OUTPUT_ON",
    "PPK2OvercurrentError",
    "SOURCE_METER_MODE",
    "SourceCaptureConfig",
    "SourceCaptureResult",
    "capture_source_meter",
    "force_output_off",
    "regulator_command",
]
