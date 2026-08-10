"""Hash-bound plan for one service-reflash plus PPK2 power-profile capture."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Mapping

import yaml

from autorole.hardware.power_profile_contract import (
    load_power_profile_build_manifest,
)
from autorole.hardware.ppk2_capture import force_output_off


SCHEMA = "autorole.exact-power-session"
EVIDENCE_SCOPE = "single_cycle_uncalibrated_provisional"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_completed_service_session(
    run_dir: str | Path,
    *,
    build_manifest_sha256: str,
    hex_sha256: str,
) -> dict[str, str]:
    """Bind a capture with pre-service marker activity to its successful reflash."""
    directory = Path(run_dir).expanduser().resolve()
    path = directory / "service_session.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("framed prefix requires a valid service session") from exc
    session = payload.get("session")
    if (
        payload.get("schema") != "autorole.exact-power-session-result"
        or payload.get("status") != "complete"
        or payload.get("flash_returncode") != 0
        or payload.get("ppk_output_off_on_return") is not True
        or not isinstance(session, Mapping)
        or session.get("power_profile_manifest_sha256") != build_manifest_sha256
        or session.get("hex_sha256") != hex_sha256
        or Path(str(payload.get("capture_manifest", ""))).resolve()
        != (directory / "manifest.json").resolve()
    ):
        raise ValueError("framed prefix service session does not match capture firmware")
    return {"path": str(path), "sha256": _sha256(path)}


def _positive_number(value: object, field: str, *, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not 0 < result <= maximum:
        raise ValueError(f"{field} must be in (0, {maximum}]")
    return result


def _positive_int(value: object, field: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise ValueError(f"{field} must be an integer in [1, {maximum}]")
    return value


def _path(value: object, field: str, *, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty path")
    declared = Path(value).expanduser()
    return (declared if declared.is_absolute() else base / declared).resolve()


@dataclass(frozen=True)
class ExactPowerSession:
    contract_path: Path
    node_id: int
    probe_serial: str
    ppk2_serial: str
    power_profile_manifest: Path
    power_profile_manifest_sha256: str
    hex_path: Path
    hex_sha256: str
    output_dir: Path
    voltage_mv: int
    prepower_seconds: float
    powered_seconds: float
    postpower_seconds: float
    flash_delay_seconds: float
    flash_timeout_seconds: float
    current_limit_ma: float
    overcurrent_samples: int
    recover: bool
    programmer_container_image: str
    evidence_scope: str
    model_evidence: Mapping[str, object]

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            "schema_version": 1,
            "contract_path": str(self.contract_path),
            "node_id": self.node_id,
            "probe_serial": self.probe_serial,
            "ppk2_serial": self.ppk2_serial,
            "power_profile_manifest": str(self.power_profile_manifest),
            "power_profile_manifest_sha256": self.power_profile_manifest_sha256,
            "hex_path": str(self.hex_path),
            "hex_sha256": self.hex_sha256,
            "output_dir": str(self.output_dir),
            "voltage_mv": self.voltage_mv,
            "prepower_seconds": self.prepower_seconds,
            "powered_seconds": self.powered_seconds,
            "postpower_seconds": self.postpower_seconds,
            "flash_delay_seconds": self.flash_delay_seconds,
            "flash_timeout_seconds": self.flash_timeout_seconds,
            "current_limit_ma": self.current_limit_ma,
            "overcurrent_samples": self.overcurrent_samples,
            "recover": self.recover,
            "programmer_container_image": self.programmer_container_image,
            "evidence_scope": self.evidence_scope,
            "model_evidence": dict(self.model_evidence),
        }


def load_exact_power_session(path: str | Path) -> ExactPowerSession:
    contract_path = Path(path).expanduser().resolve()
    try:
        payload = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load exact power session: {contract_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("exact power session must be a mapping")
    expected = {
        "schema",
        "schema_version",
        "node_id",
        "probe_serial",
        "ppk2_serial",
        "power_profile_manifest",
        "power_profile_manifest_sha256",
        "hex_sha256",
        "output_dir",
        "voltage_mv",
        "prepower_seconds",
        "powered_seconds",
        "postpower_seconds",
        "flash_delay_seconds",
        "flash_timeout_seconds",
        "current_limit_ma",
        "overcurrent_samples",
        "recover",
        "programmer_container_image",
        "evidence_scope",
    }
    if set(payload) != expected:
        raise ValueError("exact power session fields are incomplete or unsupported")
    if payload["schema"] != SCHEMA or payload["schema_version"] != 1:
        raise ValueError("unsupported exact power session schema")
    if payload["evidence_scope"] != EVIDENCE_SCOPE:
        raise ValueError("exact power session evidence scope is unsupported")
    if not isinstance(payload["node_id"], int) or isinstance(payload["node_id"], bool):
        raise ValueError("node_id must be an integer")
    for field in ("probe_serial", "ppk2_serial"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    if not isinstance(payload["recover"], bool):
        raise ValueError("recover must be boolean")
    image = payload["programmer_container_image"]
    if not isinstance(image, str) or not image.strip() or " " in image:
        raise ValueError("programmer_container_image must be a non-empty image reference")

    manifest_path = _path(
        payload["power_profile_manifest"],
        "power_profile_manifest",
        base=contract_path.parent,
    )
    expected_manifest_sha = str(payload["power_profile_manifest_sha256"]).lower()
    if _sha256(manifest_path) != expected_manifest_sha:
        raise ValueError("power-profile build manifest SHA-256 changed")
    binding = load_power_profile_build_manifest(manifest_path)
    model_evidence = binding.get("model_evidence")
    if not isinstance(model_evidence, Mapping):
        raise ValueError("exact power session requires resource-bound model evidence")
    hex_path = manifest_path.parent / "zephyr.hex"
    expected_hex_sha = str(payload["hex_sha256"]).lower()
    if binding.get("hex_sha256") != expected_hex_sha or _sha256(hex_path) != expected_hex_sha:
        raise ValueError("exact power session HEX SHA-256 changed")

    voltage = _positive_int(payload["voltage_mv"], "voltage_mv", maximum=3600)
    if voltage < 1700:
        raise ValueError("voltage_mv must be at least 1700")
    return ExactPowerSession(
        contract_path=contract_path,
        node_id=int(payload["node_id"]),
        probe_serial=str(payload["probe_serial"]),
        ppk2_serial=str(payload["ppk2_serial"]),
        power_profile_manifest=manifest_path,
        power_profile_manifest_sha256=expected_manifest_sha,
        hex_path=hex_path,
        hex_sha256=expected_hex_sha,
        output_dir=_path(payload["output_dir"], "output_dir", base=contract_path.parent),
        voltage_mv=voltage,
        prepower_seconds=_positive_number(
            payload["prepower_seconds"], "prepower_seconds", maximum=10
        ),
        powered_seconds=_positive_number(
            payload["powered_seconds"], "powered_seconds", maximum=180
        ),
        postpower_seconds=_positive_number(
            payload["postpower_seconds"], "postpower_seconds", maximum=10
        ),
        flash_delay_seconds=_positive_number(
            payload["flash_delay_seconds"], "flash_delay_seconds", maximum=10
        ),
        flash_timeout_seconds=_positive_number(
            payload["flash_timeout_seconds"], "flash_timeout_seconds", maximum=120
        ),
        current_limit_ma=_positive_number(
            payload["current_limit_ma"], "current_limit_ma", maximum=100
        ),
        overcurrent_samples=_positive_int(
            payload["overcurrent_samples"], "overcurrent_samples", maximum=100_000
        ),
        recover=payload["recover"],
        programmer_container_image=image,
        evidence_scope=EVIDENCE_SCOPE,
        model_evidence=dict(model_evidence),
    )


def session_commands(
    session: ExactPowerSession,
    *,
    ppk_port: str,
    openocd_root: str | Path,
) -> dict[str, list[str]]:
    repo = Path(__file__).resolve().parents[3]
    root = Path(openocd_root).expanduser().resolve()
    command = "init; "
    if session.recover:
        command += "nrf52_recover; "
    command += f"reset halt; program {session.hex_path} verify reset exit"
    openocd_args = [
        "/openocd/bin/openocd",
        "-s",
        "/openocd/openocd/scripts",
        "-f",
        "interface/jlink.cfg",
        "-c",
        "transport select swd",
        "-c",
        f"adapter serial {session.probe_serial}",
        "-f",
        "target/nordic/nrf52.cfg",
        "-c",
        command.replace(str(session.hex_path), "/firmware/zephyr.hex"),
    ]
    return {
        "capture": [
            "uv",
            "run",
            "--frozen",
            "python",
            str(repo / "scripts/hardware/ppk2.py"),
            "capture-source",
            "--serial",
            session.ppk2_serial,
            "--port",
            ppk_port,
            "--out",
            str(session.output_dir),
            "--voltage-mv",
            str(session.voltage_mv),
            "--prepower-seconds",
            str(session.prepower_seconds),
            "--powered-seconds",
            str(session.powered_seconds),
            "--postpower-seconds",
            str(session.postpower_seconds),
            "--current-limit-ma",
            str(session.current_limit_ma),
            "--overcurrent-samples",
            str(session.overcurrent_samples),
            "--power-profile-manifest",
            str(session.power_profile_manifest),
            "--confirm-source-meter-wiring",
        ],
        "flash": [
            "docker",
            "run",
            "--rm",
            "--privileged",
            "-v",
            f"{root}:/openocd:ro",
            "-v",
            f"{session.hex_path.parent}:/firmware:ro",
            session.programmer_container_image,
            *openocd_args,
        ],
    }


def _stop_capture(process: subprocess.Popen[str]) -> tuple[str, str]:
    if process.poll() is None:
        process.terminate()
    try:
        return process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.communicate(timeout=5)


def execute_session(
    session: ExactPowerSession,
    commands: Mapping[str, list[str]],
    *,
    ppk_port: str,
) -> dict[str, object]:
    """Run one bounded service flash while the independent PPK reader remains active."""
    if session.output_dir.exists():
        raise FileExistsError(f"capture output already exists: {session.output_dir}")
    if shutil.which(commands["flash"][0]) is None:
        raise FileNotFoundError(f"programmer executable is missing: {commands['flash'][0]}")
    repo = Path(__file__).resolve().parents[3]
    capture: subprocess.Popen[str] | None = None
    flash_result: subprocess.CompletedProcess[str] | None = None
    capture_stdout = ""
    capture_stderr = ""
    force_output_off(ppk_port)
    try:
        capture = subprocess.Popen(
            commands["capture"],
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(session.flash_delay_seconds)
        if capture.poll() is not None:
            capture_stdout, capture_stderr = capture.communicate()
            raise RuntimeError(
                f"PPK2 capture exited before flashing: rc={capture.returncode}; "
                f"stderr={capture_stderr.strip()}"
            )
        flash_result = subprocess.run(
            commands["flash"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=session.flash_timeout_seconds,
            check=False,
        )
        if flash_result.returncode != 0:
            raise RuntimeError(
                f"OpenOCD failed with rc={flash_result.returncode}: "
                f"{flash_result.stderr.strip()}"
            )
        capture_stdout, capture_stderr = capture.communicate(
            timeout=(
                session.powered_seconds
                + session.prepower_seconds
                + session.postpower_seconds
                + 15
            )
        )
        if capture.returncode != 0:
            raise RuntimeError(
                f"PPK2 capture failed with rc={capture.returncode}: "
                f"{capture_stderr.strip()}"
            )
    except Exception:
        if capture is not None:
            capture_stdout, capture_stderr = _stop_capture(capture)
        raise
    finally:
        force_output_off(ppk_port)

    manifest_path = session.output_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("completed capture did not produce a valid manifest") from exc
    if manifest.get("status") != "complete":
        raise RuntimeError("completed capture manifest is not complete")
    captured_profile = manifest.get("power_profile")
    if not isinstance(captured_profile, Mapping):
        raise RuntimeError("capture manifest is missing power-profile evidence")
    if captured_profile.get("hex_sha256") != session.hex_sha256:
        raise RuntimeError("capture manifest firmware identity disagrees with the session")
    result = {
        "schema": "autorole.exact-power-session-result",
        "schema_version": 1,
        "status": "complete",
        "evidence_scope": session.evidence_scope,
        "session": session.as_dict(),
        "commands": {key: list(value) for key, value in commands.items()},
        "capture_manifest": str(manifest_path),
        "capture_stdout": capture_stdout,
        "capture_stderr": capture_stderr,
        "flash_returncode": flash_result.returncode if flash_result is not None else None,
        "flash_stdout": flash_result.stdout if flash_result is not None else "",
        "flash_stderr": flash_result.stderr if flash_result is not None else "",
        "ppk_output_off_on_return": True,
    }
    result_path = session.output_dir / "service_session.json"
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(result_path)
    return result


__all__ = [
    "EVIDENCE_SCOPE",
    "ExactPowerSession",
    "execute_session",
    "load_exact_power_session",
    "session_commands",
    "validate_completed_service_session",
]
