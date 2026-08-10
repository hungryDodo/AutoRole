"""Build-artifact publishing helpers for the marker power profile."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Mapping

from autorole.hardware.power_profile_contract import (
    BUILD_MANIFEST_SCHEMA,
    OPERATOR_BATCH_CONTRACT,
    sha256_file,
)


@dataclass(frozen=True)
class ResourceModelEvidence:
    resource_report_path: Path
    resource_report_sha256: str
    generated_dir: Path
    weights_path: Path
    weights_sha256: str
    artifact_identity_sha256: str
    checkpoint_sha256: str
    kernel: str
    cmsis_output_tile: int | None
    cmsis_message_batch: int

    def manifest_dict(self) -> dict[str, object]:
        return {
            "schema": "autorole.power-profile-model-evidence",
            "schema_version": 1,
            "resource_report_path": "resource_report.json",
            "resource_report_sha256": self.resource_report_sha256,
            "weights_path": "weights_autorole.h",
            "weights_sha256": self.weights_sha256,
            "artifact_identity_sha256": self.artifact_identity_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "kernel": self.kernel,
            "cmsis_output_tile": self.cmsis_output_tile,
            "cmsis_message_batch": self.cmsis_message_batch,
        }

    def plan_dict(self) -> dict[str, object]:
        return {
            **self.manifest_dict(),
            "resource_report_source": str(self.resource_report_path),
            "generated_dir": str(self.generated_dir),
            "weights_source": str(self.weights_path),
        }


def _resolve_existing(path_value: object, *, report_path: Path) -> Path:
    if not isinstance(path_value, str) or not path_value.strip():
        raise ValueError("resource model path must be a non-empty string")
    declared = Path(path_value).expanduser()
    candidates = (
        (declared,) if declared.is_absolute() else (Path.cwd() / declared, report_path.parent / declared)
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    raise ValueError(f"resource model file is missing: {path_value}")


def _sha_field(value: object, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{field} must be a SHA-256 string") from exc
    return value.lower()


def load_resource_model_evidence(
    resource_report: str | Path, artifact_identity_sha256: str
) -> ResourceModelEvidence:
    """Bind a QAT weight header and kernel contract from one resource candidate."""
    report_path = Path(resource_report).expanduser().resolve()
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load resource report: {report_path}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != "autorole.capacity-search":
        raise ValueError("unsupported resource report schema")
    identity = _sha_field(artifact_identity_sha256, "artifact_identity_sha256")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("resource report candidates must be a list")
    matches = [row for row in candidates if row.get("artifact_identity_sha256") == identity]
    if len(matches) != 1 or not isinstance(matches[0], dict):
        raise ValueError("resource report must contain exactly one matching artifact identity")
    row = matches[0]

    files = row.get("artifact_files")
    weights_row = files.get("weights_header") if isinstance(files, Mapping) else None
    if not isinstance(weights_row, Mapping):
        raise ValueError("resource candidate is missing weights-header evidence")
    weights_path = _resolve_existing(weights_row.get("path"), report_path=report_path)
    weights_sha = _sha_field(weights_row.get("sha256"), "weights_header.sha256")
    if sha256_file(weights_path) != weights_sha:
        raise ValueError("resource candidate weights SHA-256 no longer matches")

    weight_source = row.get("weight_source")
    if not isinstance(weight_source, Mapping) or weight_source.get("kind") != "qat_checkpoint":
        raise ValueError("power profiling requires a QAT checkpoint weight source")
    checkpoint_sha = _sha_field(
        weight_source.get("checkpoint_sha256"), "checkpoint_sha256"
    )
    checkpoint = weight_source.get("checkpoint")
    if not isinstance(checkpoint, Mapping) or checkpoint.get("sha256") != checkpoint_sha:
        raise ValueError("resource candidate checkpoint evidence is inconsistent")
    checkpoint_path = _resolve_existing(checkpoint.get("path"), report_path=report_path)
    if sha256_file(checkpoint_path) != checkpoint_sha:
        raise ValueError("resource candidate checkpoint SHA-256 no longer matches")

    deployment = row.get("deployment_contract")
    if not isinstance(deployment, Mapping):
        raise ValueError("resource candidate is missing its deployment contract")
    kernel = str(deployment.get("kernel", ""))
    if kernel not in {"scalar_q7", "direct_smlad_q7", "cmsis_s8_s32_tile"}:
        raise ValueError("resource candidate kernel is unsupported")
    tile = deployment.get("cmsis_output_tile")
    batch = deployment.get("cmsis_message_batch")
    if kernel == "cmsis_s8_s32_tile":
        if not isinstance(tile, int) or isinstance(tile, bool) or tile <= 0:
            raise ValueError("cmsis_output_tile must be a positive integer for CMSIS")
    elif tile is not None:
        raise ValueError("cmsis_output_tile must be null for non-CMSIS kernels")
    if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
        raise ValueError("cmsis_message_batch must be a positive integer")
    generated_dir = Path(str(row.get("generated_dir", weights_path.parent))).expanduser()
    if not generated_dir.is_absolute():
        generated_dir = (Path.cwd() / generated_dir).resolve()
    else:
        generated_dir = generated_dir.resolve()
    if weights_path.parent != generated_dir:
        raise ValueError("resource candidate generated directory disagrees with weights path")
    return ResourceModelEvidence(
        resource_report_path=report_path,
        resource_report_sha256=sha256_file(report_path),
        generated_dir=generated_dir,
        weights_path=weights_path,
        weights_sha256=weights_sha,
        artifact_identity_sha256=identity,
        checkpoint_sha256=checkpoint_sha,
        kernel=kernel,
        cmsis_output_tile=tile,
        cmsis_message_batch=batch,
    )


def power_profile_manifest(
    hex_path: str | Path,
    *,
    repeats: int,
    role_seconds: int,
    model_evidence: ResourceModelEvidence | None = None,
) -> dict[str, object]:
    source = Path(hex_path)
    if not source.is_file():
        raise FileNotFoundError(f"power-profile HEX is missing: {source}")
    if repeats <= 0 or role_seconds <= 0:
        raise ValueError("power-profile repeats and role seconds must be positive")
    digest = sha256_file(source)
    manifest: dict[str, object] = {
        "schema": BUILD_MANIFEST_SCHEMA,
        "schema_version": 2 if model_evidence is not None else 1,
        "board": "nrf52840dk/nrf52840",
        "hex_path": "zephyr.hex",
        "hex_sha256": digest,
        "firmware_sha256": digest,
        "operator_batch_contract": OPERATOR_BATCH_CONTRACT,
        "operator_batch_repeats": int(repeats),
        "role_seconds": int(role_seconds),
        "gpio_markers_enabled": True,
        "uart_markers_enabled": False,
        "logging_enabled": False,
    }
    if model_evidence is not None:
        manifest["model_evidence"] = model_evidence.manifest_dict()
    return manifest


def publish_power_profile_artifact(
    hex_path: str | Path,
    out_dir: str | Path,
    *,
    repeats: int,
    role_seconds: int,
    model_evidence: ResourceModelEvidence | None = None,
) -> tuple[Path, dict[str, object]]:
    destination = Path(out_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"power-profile artifact directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = power_profile_manifest(
        hex_path,
        repeats=repeats,
        role_seconds=role_seconds,
        model_evidence=model_evidence,
    )
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.", dir=destination.parent
    ) as temporary:
        staged = Path(temporary)
        shutil.copyfile(hex_path, staged / "zephyr.hex")
        if model_evidence is not None:
            shutil.copyfile(model_evidence.weights_path, staged / "weights_autorole.h")
            shutil.copyfile(
                model_evidence.resource_report_path, staged / "resource_report.json"
            )
        (staged / "power_profile_build_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        staged.replace(destination)
    return destination / "power_profile_build_manifest.json", manifest


__all__ = [
    "ResourceModelEvidence",
    "load_resource_model_evidence",
    "power_profile_manifest",
    "publish_power_profile_artifact",
]
