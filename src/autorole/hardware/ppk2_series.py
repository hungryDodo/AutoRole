"""Fail-closed orchestration for repeated measurements of one unchanged firmware.

This module does not build or flash firmware.  The caller supplies one firmware SHA-256
identity, and each repetition delegates exactly one bounded PPK2 OFF/ON/OFF capture to
``capture_source_meter`` before role analysis and series aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from autorole.hardware.ppk2_capture import (
    SourceCaptureConfig,
    SourceCaptureResult,
    capture_source_meter,
    force_output_off,
)
from autorole.hardware.ppk2_energy import (
    DEFAULT_ROLE_ORDER,
    aggregate_role_captures,
    analyze_role_capture,
)
from autorole.hardware.power_profile_contract import (
    exploratory_power_profile_binding,
    validate_power_profile_binding,
)


_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_POWER_CYCLE_COMMANDS = ("output_off_preflight", "output_on", "output_off")


class PPK2SeriesContractError(ValueError):
    """A capture backend returned evidence that violates the repeat contract."""


class PPK2SeriesShutdownError(RuntimeError):
    """The primary operation failed and the emergency output-OFF attempt also failed."""


@dataclass(frozen=True)
class SameFirmwareSeriesConfig:
    """Configuration for independent repeats without any intervening reflash."""

    output_dir: Path
    port: str
    firmware_sha256: str
    serial_number: str | None = None
    repetitions: int = 3
    voltage_mv: int = 3000
    prepower_seconds: float = 0.25
    powered_seconds: float = 2.0
    postpower_seconds: float = 0.25
    current_limit_ma: float = 50.0
    overcurrent_samples: int = 100
    read_chunk_bytes: int = 4096
    timeout_slack_seconds: float = 3.0
    role_order: tuple[str, ...] = DEFAULT_ROLE_ORDER
    operator_batch_repeats: int | None = None
    operator_batch_contract: str = "operator_batch_v1"
    power_profile_evidence: Mapping[str, object] | None = None
    unsafe_exploratory: bool = False
    dry_run: bool = False

    def validate(self) -> None:
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("PPK2 port must be a non-empty string")
        if not isinstance(self.firmware_sha256, str) or not _SHA256.fullmatch(
            self.firmware_sha256
        ):
            raise ValueError("firmware_sha256 must contain exactly 64 hexadecimal characters")
        if not isinstance(self.repetitions, int) or isinstance(self.repetitions, bool):
            raise ValueError("repetitions must be an integer")
        if not 1 <= self.repetitions <= 100:
            raise ValueError("repetitions must be between 1 and 100")
        if self.prepower_seconds <= 0:
            raise ValueError("independent repeats require a positive powered-off baseline")
        if not self.role_order or any(
            not isinstance(role, str) or not role.strip() for role in self.role_order
        ):
            raise ValueError("role_order must contain non-empty strings")
        if len(set(self.role_order)) != len(self.role_order):
            raise ValueError("role_order must not contain duplicates")
        if self.operator_batch_repeats is not None and (
            not isinstance(self.operator_batch_repeats, int)
            or isinstance(self.operator_batch_repeats, bool)
            or self.operator_batch_repeats <= 0
        ):
            raise ValueError("operator_batch_repeats must be a positive integer")
        if not self.operator_batch_contract.strip():
            raise ValueError("operator_batch_contract must be non-empty")
        self.resolved_power_profile()
        self.capture_config(Path("unused-validation-output")).validate()
        _safe_new_output_dir(self.output_dir)

    def resolved_power_profile(self) -> dict[str, object]:
        if self.power_profile_evidence is None:
            if not self.unsafe_exploratory:
                raise ValueError(
                    "unverified firmware identity requires explicit unsafe_exploratory"
                )
            return exploratory_power_profile_binding(
                self.firmware_sha256,
                self.operator_batch_repeats,
                self.operator_batch_contract,
            )
        binding = validate_power_profile_binding(
            self.power_profile_evidence, verify_files=True
        )
        if binding["calibration_evidence_eligible"] is not True:
            raise ValueError("power_profile_evidence must come from a verified build manifest")
        if binding["firmware_sha256"] != self.firmware_sha256.lower():
            raise ValueError("firmware_sha256 does not match the verified build manifest")
        if (
            self.operator_batch_repeats is not None
            and self.operator_batch_repeats != binding["operator_batch_repeats"]
        ):
            raise ValueError("operator_batch_repeats does not match the verified build manifest")
        if self.operator_batch_contract != binding["operator_batch_contract"]:
            raise ValueError("operator_batch_contract does not match the verified build manifest")
        return binding

    def capture_config(self, run_dir: Path) -> SourceCaptureConfig:
        return SourceCaptureConfig(
            port=self.port,
            serial_number=self.serial_number,
            output_dir=run_dir,
            voltage_mv=self.voltage_mv,
            prepower_seconds=self.prepower_seconds,
            powered_seconds=self.powered_seconds,
            postpower_seconds=self.postpower_seconds,
            current_limit_ma=self.current_limit_ma,
            overcurrent_samples=self.overcurrent_samples,
            read_chunk_bytes=self.read_chunk_bytes,
            timeout_slack_seconds=self.timeout_slack_seconds,
            power_profile_evidence=self.resolved_power_profile(),
        )


@dataclass(frozen=True)
class SameFirmwareSeriesResult:
    status: str
    dry_run: bool
    output_dir: Path
    run_dirs: tuple[Path, ...]
    manifest_path: Path | None
    aggregate_path: Path | None

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "dry_run": self.dry_run,
            "output_dir": str(self.output_dir),
            "run_dirs": [str(path) for path in self.run_dirs],
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "aggregate_path": str(self.aggregate_path) if self.aggregate_path else None,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_new_output_dir(value: str | Path) -> Path:
    raw = Path(value).expanduser()
    absolute = raw.absolute()
    if absolute == Path(absolute.anchor):
        raise ValueError("series output directory must not be a filesystem root")
    if absolute.exists() or absolute.is_symlink():
        raise FileExistsError(f"series output directory already exists: {absolute}")
    for parent in absolute.parents:
        if parent.is_symlink():
            raise ValueError(f"series output path traverses a symbolic link: {parent}")
    return absolute


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def plan_same_firmware_series(config: SameFirmwareSeriesConfig) -> dict:
    """Return a write-free, JSON-ready repeat plan."""
    config.validate()
    output_dir = _safe_new_output_dir(config.output_dir)
    profile = config.resolved_power_profile()
    return {
        "schema": "autorole.ppk2-same-firmware-series-plan",
        "schema_version": 1,
        "operation": "same_firmware_measurement_only",
        "dry_run": config.dry_run,
        "plan_is_write_free": True,
        "reflash_included": False,
        "firmware_sha256": config.firmware_sha256.lower(),
        "serial_number": config.serial_number,
        "port": config.port,
        "repetitions": config.repetitions,
        "output_dir": str(output_dir),
        "power_cycle_contract": list(_POWER_CYCLE_COMMANDS),
        "run_dirs": [
            str(output_dir / f"repeat-{index:03d}")
            for index in range(1, config.repetitions + 1)
        ],
        "aggregate_path": str(output_dir / "role_energy_series.json"),
        "power_profile": profile,
        "calibration_evidence_eligible": profile["calibration_evidence_eligible"],
        "operator_batch_repeats": profile["operator_batch_repeats"],
        "operator_batch_contract": profile["operator_batch_contract"],
    }


def _ordered_commands(command_names: Sequence[str]) -> bool:
    cursor = 0
    for required in _POWER_CYCLE_COMMANDS:
        try:
            cursor = command_names.index(required, cursor) + 1
        except ValueError:
            return False
    return command_names.count("output_on") == 1


def _verify_capture_cycle(
    result: SourceCaptureResult,
    expected_dir: Path,
    expected_power_profile: Mapping[str, object],
) -> dict:
    result_dir = Path(result.output_dir).resolve()
    if result_dir != expected_dir.resolve():
        raise PPK2SeriesContractError("capture backend returned an unexpected output directory")
    manifest_path = Path(result.manifest_path)
    raw_path = Path(result.raw_path)
    if manifest_path.resolve() != (expected_dir / "manifest.json").resolve():
        raise PPK2SeriesContractError("capture manifest is outside the expected repeat directory")
    if raw_path.resolve() != (expected_dir / "samples.raw32le").resolve():
        raise PPK2SeriesContractError("capture raw path is outside the expected repeat directory")
    if not manifest_path.is_file() or not raw_path.is_file():
        raise PPK2SeriesContractError("capture backend did not retain manifest and raw evidence")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    command_names = [
        str(row.get("name"))
        for row in payload.get("commands", [])
        if isinstance(row, dict)
    ]
    if result.status != "complete" or payload.get("status") != "complete":
        raise PPK2SeriesContractError("repeat capture is not complete")
    if not _ordered_commands(command_names):
        raise PPK2SeriesContractError("repeat lacks one ordered PPK2 OFF/ON/OFF cycle")
    if int(payload.get("prepower_samples", 0)) <= 0:
        raise PPK2SeriesContractError("repeat lacks a sampled powered-off baseline")
    if int(payload.get("powered_samples", 0)) <= 0:
        raise PPK2SeriesContractError("repeat lacks a powered measurement interval")
    if payload.get("output_enabled_on_close") is not False:
        raise PPK2SeriesContractError("capture did not prove PPK2 output disabled on close")
    if payload.get("sampling_on_close") is not False:
        raise PPK2SeriesContractError("capture did not prove sampling stopped on close")
    captured_profile = validate_power_profile_binding(
        payload.get("power_profile"), verify_files=True
    )
    if captured_profile != dict(expected_power_profile):
        raise PPK2SeriesContractError(
            "capture firmware/profile evidence does not match the series plan"
        )
    return payload


def run_same_firmware_series(
    config: SameFirmwareSeriesConfig,
    *,
    capture_fn: Callable[[SourceCaptureConfig], SourceCaptureResult] = capture_source_meter,
    analyze_fn: Callable[..., dict] = analyze_role_capture,
    aggregate_fn: Callable[..., dict] = aggregate_role_captures,
    force_off_fn: Callable[[str], None] = force_output_off,
) -> SameFirmwareSeriesResult:
    """Capture, analyze, and aggregate unchanged firmware with fail-safe output shutdown."""
    plan = plan_same_firmware_series(config)
    output_dir = Path(plan["output_dir"])
    run_dirs = tuple(Path(path) for path in plan["run_dirs"])
    if config.dry_run:
        return SameFirmwareSeriesResult(
            status="planned",
            dry_run=True,
            output_dir=output_dir,
            run_dirs=run_dirs,
            manifest_path=None,
            aggregate_path=None,
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    manifest_path = output_dir / "series_manifest.json"
    aggregate_path = output_dir / "role_energy_series.json"
    power_profile = config.resolved_power_profile()
    manifest: dict = {
        "schema": "autorole.ppk2-same-firmware-series",
        "schema_version": 1,
        "status": "running",
        "started_at": _now(),
        "operation": "same_firmware_measurement_only",
        "reflash_included": False,
        "firmware_sha256": config.firmware_sha256.lower(),
        "repetitions_requested": config.repetitions,
        "power_cycle_contract": list(_POWER_CYCLE_COMMANDS),
        "power_profile": power_profile,
        "calibration_evidence_eligible": power_profile[
            "calibration_evidence_eligible"
        ],
        "operator_batch_repeats": power_profile["operator_batch_repeats"],
        "operator_batch_contract": power_profile["operator_batch_contract"],
        "runs": [
            {"index": index, "output_dir": str(run_dir), "status": "pending"}
            for index, run_dir in enumerate(run_dirs, 1)
        ],
    }
    _atomic_json(manifest_path, manifest)
    stage = "initial_off"
    active_run: dict | None = None
    try:
        for index, (run_dir, run_row) in enumerate(zip(run_dirs, manifest["runs"]), 1):
            active_run = run_row
            stage = f"repeat_{index:03d}_preflight_off"
            force_off_fn(config.port)
            run_row["status"] = "capturing"
            run_row["started_at"] = _now()
            _atomic_json(manifest_path, manifest)

            stage = f"repeat_{index:03d}_capture"
            capture_result = capture_fn(config.capture_config(run_dir))
            stage = f"repeat_{index:03d}_post_capture_off"
            force_off_fn(config.port)
            stage = f"repeat_{index:03d}_capture_contract"
            capture_manifest = _verify_capture_cycle(
                capture_result, run_dir, power_profile
            )
            run_row["capture_manifest"] = str(capture_result.manifest_path)
            run_row["sample_count"] = int(capture_result.sample_count)
            run_row["power_cycle_verified"] = True
            run_row["prepower_samples"] = int(capture_manifest["prepower_samples"])

            stage = f"repeat_{index:03d}_analysis"
            analysis_path = run_dir / "role_energy.json"
            provenance = {
                "firmware_sha256": power_profile["firmware_sha256"],
                "repeat_index": index,
                "independent_ppk_power_cycle": True,
                "reflash_performed": False,
            }
            if power_profile["operator_batch_repeats"] is not None:
                provenance.update(
                    operator_batch_repeats=power_profile["operator_batch_repeats"],
                    operator_batch_contract=power_profile["operator_batch_contract"],
                )
            analyze_fn(
                run_dir,
                output=analysis_path,
                role_order=config.role_order,
                provenance=provenance,
            )
            if not analysis_path.is_file():
                raise PPK2SeriesContractError("analysis backend did not retain role_energy.json")
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
            if analysis.get("capture_status") != "complete":
                raise PPK2SeriesContractError("analysis did not accept a complete capture")
            if analysis.get("provenance") != provenance:
                raise PPK2SeriesContractError(
                    "analysis did not retain the same-firmware repeat provenance"
                )
            if analysis.get("power_profile_evidence") != power_profile:
                raise PPK2SeriesContractError(
                    "analysis did not retain capture-bound firmware/profile evidence"
                )
            if analysis.get("calibration_evidence_eligible") is not power_profile[
                "calibration_evidence_eligible"
            ]:
                raise PPK2SeriesContractError(
                    "analysis changed the firmware/profile evidence classification"
                )
            if power_profile["operator_batch_repeats"] is not None:
                batch = analysis.get("operator_batch", {})
                expected_batch = {
                    "contract": power_profile["operator_batch_contract"],
                    "repeats_per_burst": power_profile["operator_batch_repeats"],
                    "evidence_class": power_profile["evidence_class"],
                    "calibration_evidence_eligible": power_profile[
                        "calibration_evidence_eligible"
                    ],
                }
                if any(batch.get(key) != value for key, value in expected_batch.items()):
                    raise PPK2SeriesContractError(
                        "analysis operator-batch result does not match capture evidence"
                    )
            raw_sha256 = analysis.get("raw_sha256")
            if not isinstance(raw_sha256, str) or not _SHA256.fullmatch(raw_sha256):
                raise PPK2SeriesContractError("analysis did not retain a valid raw SHA-256")
            run_row["analysis"] = str(analysis_path)
            run_row["raw_sha256"] = raw_sha256.lower()
            run_row["status"] = "complete"
            run_row["finished_at"] = _now()
            _atomic_json(manifest_path, manifest)
            active_run = None

        stage = "aggregate"
        aggregate = aggregate_fn(run_dirs, output=aggregate_path)
        if not aggregate_path.is_file():
            raise PPK2SeriesContractError("aggregate backend did not retain series output")
        if int(aggregate.get("capture_count", -1)) != config.repetitions:
            raise PPK2SeriesContractError("aggregate capture count does not match the plan")
        stage = "final_off"
        force_off_fn(config.port)
        manifest["status"] = "complete"
        manifest["aggregate"] = str(aggregate_path)
        manifest["finished_at"] = _now()
        _atomic_json(manifest_path, manifest)
    except Exception as exc:
        shutdown_error: Exception | None = None
        try:
            force_off_fn(config.port)
        except Exception as off_exc:
            shutdown_error = off_exc
        if active_run is not None and active_run.get("status") != "complete":
            active_run["status"] = "aborted"
        manifest["status"] = "aborted"
        manifest["failed_stage"] = stage
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if shutdown_error is not None:
            manifest["emergency_off_error"] = {
                "type": type(shutdown_error).__name__,
                "message": str(shutdown_error),
            }
        manifest["finished_at"] = _now()
        _atomic_json(manifest_path, manifest)
        if shutdown_error is not None:
            raise PPK2SeriesShutdownError(
                f"{stage} failed and emergency PPK2 output-OFF also failed"
            ) from exc
        raise

    return SameFirmwareSeriesResult(
        status="complete",
        dry_run=False,
        output_dir=output_dir,
        run_dirs=run_dirs,
        manifest_path=manifest_path,
        aggregate_path=aggregate_path,
    )


__all__ = [
    "PPK2SeriesContractError",
    "PPK2SeriesShutdownError",
    "SameFirmwareSeriesConfig",
    "SameFirmwareSeriesResult",
    "plan_same_firmware_series",
    "run_same_firmware_series",
]
