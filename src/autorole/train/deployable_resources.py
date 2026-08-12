"""Strict provenance contracts for deployable quality/resource joins."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.deployable_contracts import (
    RESOURCE_KERNELS,
    _require_sha256,
    _shape_key,
    _validate_model_io,
    _validate_role_contract,
    _validate_runtime_quantization,
    quality_deployment_contract,
    validate_quality_contract,
    validate_quality_contracts,
)
from autorole.utils.provenance import verify_file_evidence


def _validate_report_contract(report: Mapping[str, object]) -> None:
    if (
        report.get("schema") != "autorole.capacity-search"
        or report.get("schema_version") != 2
    ):
        raise ValueError("resource report uses an unsupported or missing capacity schema")
    _require_sha256(report.get("resolved_config_sha256"), "resolved_config_sha256")
    _require_sha256(report.get("deployment_config_sha256"), "deployment_config_sha256")
    source = report.get("source_config")
    if not isinstance(source, str) or not source:
        raise ValueError("resource report is missing source_config")
    if report.get("artifact_identity_schema") != "autorole.capacity-artifact-v2":
        raise ValueError("resource report is missing its artifact identity schema")
    if report.get("artifact_file_schema") != "autorole.capacity-files-v2":
        raise ValueError("resource report is missing its artifact file schema")
    flash_layout = report.get("flash_layout_contract")
    if not isinstance(flash_layout, Mapping):
        raise ValueError("resource report is missing its Flash layout contract")
    flash_identity_fields = {
        "schema",
        "profile",
        "layout_id",
        "board_target",
        "layout_manifest_sha256",
        "audit_tool_sha256",
        "physical_flash",
        "application_region",
        "linker_capacity_bytes",
        "release_margin_bytes",
        "release_budget_bytes",
        "dual_slot_ota_eligible",
    }
    if not flash_identity_fields.issubset(flash_layout):
        raise ValueError("resource report has an incomplete Flash layout contract")
    flash_identity = {name: flash_layout[name] for name in flash_identity_fields}
    if (
        flash_layout.get("schema") != "autorole.flash-layout-contract.v1"
        or flash_layout.get("profile") != "single_image_no_ota"
        or flash_layout.get("dual_slot_ota_eligible") is not False
        or flash_layout.get("contract_sha256") != canonical_sha256(flash_identity)
    ):
        raise ValueError("resource report Flash layout contract is inconsistent")
    for name in ("layout_manifest_sha256", "audit_tool_sha256", "contract_sha256"):
        _require_sha256(flash_layout.get(name), f"Flash layout {name}")
    for name in ("layout_manifest", "acceptance_tool"):
        evidence = flash_layout.get(name)
        if not isinstance(evidence, Mapping):
            raise ValueError(f"resource report Flash layout is missing {name} evidence")
        _require_sha256(evidence.get("sha256"), f"Flash layout {name}")
    if (
        flash_layout["layout_manifest"].get("sha256")
        != flash_layout["layout_manifest_sha256"]
        or flash_layout["acceptance_tool"].get("sha256")
        != flash_layout["audit_tool_sha256"]
    ):
        raise ValueError("resource report Flash layout evidence SHA disagrees")
    budget = flash_layout.get("release_budget_bytes")
    margin = flash_layout.get("release_margin_bytes")
    application = flash_layout.get("application_region")
    if (
        not isinstance(budget, int)
        or isinstance(budget, bool)
        or budget <= 0
        or not isinstance(margin, int)
        or isinstance(margin, bool)
        or margin < 0
        or not isinstance(application, Mapping)
        or application.get("size_bytes") != budget + margin
    ):
        raise ValueError("resource report Flash release budget is inconsistent")
    snapshot = report.get("build_source_snapshot")
    environment = report.get("build_environment")
    if (
        not isinstance(snapshot, Mapping)
        or snapshot.get("schema") != "autorole.source-snapshot-v1"
        or not isinstance(snapshot.get("file_count"), int)
        or not isinstance(snapshot.get("files"), list)
        or not isinstance(environment, Mapping)
        or environment.get("schema") != "autorole.zephyr-build-environment-v1"
    ):
        raise ValueError("resource report is missing build source/toolchain provenance")
    _require_sha256(snapshot.get("sha256"), "build source snapshot")
    entries = snapshot["files"]
    if snapshot["file_count"] != len(entries) or canonical_sha256(entries) != snapshot[
        "sha256"
    ]:
        raise ValueError("resource report build source snapshot is inconsistent")
    for entry in entries:
        if (
            not isinstance(entry, Mapping)
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("size_bytes"), int)
        ):
            raise ValueError("resource report has an invalid build source entry")
        _require_sha256(entry.get("sha256"), "build source entry")
    if not isinstance(report.get("candidates"), list):
        raise ValueError("resource report candidates must be a JSON array")
    model_io = _validate_model_io(report.get("model_io_contract"), "resource report")
    contract = report.get("contract")
    valid_contracts = (
        {"continuous_q7_v2", "continuous_q7_task_scale_v3"}
        if model_io.get("role_mode") == "continuous"
        else {"legacy_q7_v1"}
    )
    if contract not in valid_contracts:
        raise ValueError("resource report role mode and quantization contract disagree")
    role_contract = report.get("role_contract")
    quantization = report.get("quantization_runtime_contract")
    _validate_role_contract(role_contract, model_io, "resource report")
    _validate_runtime_quantization(contract, quantization, "resource report")
    if not isinstance(report.get("training_quantization_config"), Mapping):
        raise ValueError("resource report is missing its training quantization config")
    kernel = report.get("kernel")
    if kernel not in RESOURCE_KERNELS:
        raise ValueError("resource report has an unsupported or missing kernel")
    batch = report.get("cmsis_message_batch")
    tile = report.get("cmsis_output_tile")
    if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
        raise ValueError("resource report has an invalid message batch")
    if kernel == "cmsis_s8_s32_tile":
        if not isinstance(tile, int) or isinstance(tile, bool) or tile <= 0:
            raise ValueError("CMSIS resource report is missing its output tile")
    elif tile is not None or batch != 1:
        raise ValueError("non-CMSIS resource report must use tile=null and batch=1")


def _canonical_weight_source_identity(
    weight_source: Mapping[str, object],
) -> dict[str, object]:
    """Rebuild the signed identity from one complete capacity weight source."""

    if weight_source.get("schema") != "autorole.capacity-weight-source-v1":
        raise ValueError("resource weight source has an unsupported schema")
    kind = weight_source.get("kind")
    if kind == "deterministic_untrained":
        expected = {"schema", "kind", "seed"}
        if set(weight_source) != expected:
            raise ValueError("deterministic weight source has unexpected identity fields")
        seed = weight_source.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("deterministic weight source has an invalid seed")
        return {
            "schema": "autorole.capacity-weight-source-v1",
            "kind": kind,
            "seed": seed,
        }
    if kind != "qat_checkpoint":
        raise ValueError("resource weight source has an unsupported kind")
    expected = {
        "schema",
        "kind",
        "checkpoint_sha256",
        "stage",
        "data_fingerprint",
        "split_id",
        "chain_id",
        "config_fingerprint",
        "checkpoint",
        "run_manifest",
        "evaluation",
    }
    if set(weight_source) != expected:
        raise ValueError("QAT weight source has unexpected identity fields")
    stage = weight_source.get("stage")
    if not isinstance(stage, str) or not stage:
        raise ValueError("QAT weight source has an invalid stage")
    identity = {
        "schema": "autorole.capacity-weight-source-v1",
        "kind": kind,
        "checkpoint_sha256": _require_sha256(
            weight_source.get("checkpoint_sha256"), "QAT resource checkpoint"
        ),
        "stage": stage,
        "data_fingerprint": _require_sha256(
            weight_source.get("data_fingerprint"), "QAT resource data fingerprint"
        ),
        "split_id": _require_sha256(
            weight_source.get("split_id"), "QAT resource split ID"
        ),
        "chain_id": _require_sha256(
            weight_source.get("chain_id"), "QAT resource chain ID"
        ),
        "config_fingerprint": _require_sha256(
            weight_source.get("config_fingerprint"), "QAT resource config fingerprint"
        ),
    }
    return identity


def _validate_candidate_row(
    report: Mapping[str, object], row: Mapping[str, object], *, verify_files: bool
) -> dict:
    if not isinstance(row.get("shape"), Mapping):
        raise ValueError("successful resource row is missing its exact shape")
    _shape_key(row["shape"])
    contract = row.get("deployment_contract")
    identity = row.get("artifact_identity")
    digest = _require_sha256(
        row.get("artifact_identity_sha256"), "candidate artifact identity"
    )
    if not isinstance(contract, Mapping) or not isinstance(identity, Mapping):
        raise ValueError("successful resource row is missing its deployment identity")
    required = {
        "resolved_config_sha256",
        "candidate_config_sha256",
        "deployment_config_sha256",
        "quantization_contract",
        "quantization_runtime_contract",
        "training_quantization_config",
        "role_contract",
        "model_io_contract",
        "kernel",
        "cmsis_output_tile",
        "cmsis_message_batch",
        "flash_layout_contract_sha256",
    }
    if not required.issubset(contract):
        raise ValueError("successful resource row has an incomplete deployment contract")
    for name in (
        "resolved_config_sha256",
        "candidate_config_sha256",
        "deployment_config_sha256",
    ):
        _require_sha256(contract[name], f"candidate {name}")
    if contract["resolved_config_sha256"] != report["resolved_config_sha256"]:
        raise ValueError("candidate and resource report config SHA disagree")
    report_fields = {
        "quantization_contract": "contract",
        "quantization_runtime_contract": "quantization_runtime_contract",
        "training_quantization_config": "training_quantization_config",
        "role_contract": "role_contract",
        "kernel": "kernel",
        "cmsis_output_tile": "cmsis_output_tile",
        "cmsis_message_batch": "cmsis_message_batch",
        "flash_layout_contract_sha256": "flash_layout_contract.contract_sha256",
    }
    report_values = {
        **report,
        "flash_layout_contract.contract_sha256": report["flash_layout_contract"][
            "contract_sha256"
        ],
    }
    if any(contract[name] != report_values[field] for name, field in report_fields.items()):
        raise ValueError("candidate and resource report deployment contracts disagree")
    if identity.get("deployment_contract") != contract:
        raise ValueError("candidate identity does not contain its deployment contract")
    weight_source = row.get("weight_source")
    weight_source_identity = row.get("weight_source_identity")
    if (
        not isinstance(weight_source, Mapping)
        or not isinstance(weight_source_identity, Mapping)
    ):
        raise ValueError("candidate identity is missing its weight source")
    canonical_weight_source_identity = _canonical_weight_source_identity(weight_source)
    if (
        dict(weight_source_identity) != canonical_weight_source_identity
        or identity.get("weight_source") != canonical_weight_source_identity
    ):
        raise ValueError(
            "candidate identity disagrees with canonical weight source identity"
        )
    if weight_source.get("kind") == "qat_checkpoint":
        for name in ("checkpoint", "run_manifest", "evaluation"):
            evidence = weight_source.get(name)
            if not isinstance(evidence, Mapping):
                raise ValueError(f"QAT resource row is missing {name} evidence")
            _require_sha256(evidence.get("sha256"), f"QAT {name}")
            if verify_files:
                verify_file_evidence(dict(evidence))
        if (
            weight_source.get("checkpoint_sha256")
            != weight_source["checkpoint"].get("sha256")
        ):
            raise ValueError("QAT resource checkpoint identity is inconsistent")
    if identity.get("schema") != report["artifact_identity_schema"]:
        raise ValueError("candidate and report artifact schemas disagree")
    environment = report["build_environment"]
    compiler = environment.get("compiler") or {}
    expected_build_inputs = {
        "source_snapshot_sha256": report["build_source_snapshot"]["sha256"],
        "module_revisions": environment.get("module_revisions"),
        "west_version": environment.get("west_version"),
        "sdk_version": environment.get("sdk_version"),
        "compiler_sha256": compiler.get("sha256"),
        "compiler_version": compiler.get("version"),
    }
    if identity.get("build_inputs") != expected_build_inputs:
        raise ValueError("candidate identity does not bind report source/toolchain inputs")
    if canonical_sha256(identity) != digest:
        raise ValueError("candidate artifact identity SHA does not match its payload")
    if identity.get("shape") != row["shape"]:
        raise ValueError("candidate identity and resource shape disagree")
    row_schedule = row.get("schedule")
    identity_schedule = identity.get("schedule")
    if not isinstance(row_schedule, Mapping) or not isinstance(identity_schedule, Mapping):
        raise ValueError("candidate identity is missing its schedule")
    schedule_fields = ("base_period_ms", "inference_stride", "communication_rounds")
    if any(identity_schedule.get(name) != row_schedule.get(name) for name in schedule_fields):
        raise ValueError("candidate identity and schedule disagree")
    if "firmware_node_id" in identity_schedule or "firmware_node_id" in row_schedule:
        node_id = identity_schedule.get("firmware_node_id")
        if (
            isinstance(node_id, bool)
            or not isinstance(node_id, int)
            or not 0 <= node_id <= 65535
            or row_schedule.get("firmware_node_id") != node_id
        ):
            raise ValueError("candidate identity and firmware node ID disagree")
    candidate_id = row.get("candidate_id")
    if not isinstance(candidate_id, str) or digest[:12] not in candidate_id:
        raise ValueError("candidate ID is not linked to its artifact SHA")
    if any(digest not in str(row.get(field, "")) for field in ("generated_dir", "build_dir")):
        raise ValueError("candidate artifact paths are not identity-scoped")
    files = row.get("artifact_files")
    if (
        not isinstance(files, Mapping)
        or files.get("schema") != report["artifact_file_schema"]
    ):
        raise ValueError("successful resource row is missing artifact file evidence")
    expected_paths = {
        "weights_header": (
            Path(str(row["generated_dir"])) / "weights_autorole.h"
        ).resolve(),
        "diagnostic_elf": (
            Path(str(row["build_dir"])) / "zephyr" / "zephyr.elf"
        ).resolve(),
        "firmware_image": (
            Path(str(row["build_dir"])) / "zephyr" / "zephyr.hex"
        ).resolve(),
    }
    for name, expected_path in expected_paths.items():
        evidence = files.get(name)
        if not isinstance(evidence, Mapping):
            raise ValueError(f"successful resource row is missing {name} evidence")
        if Path(str(evidence.get("path"))).resolve() != expected_path:
            raise ValueError(f"successful resource row has a mismatched {name} path")
        _require_sha256(evidence.get("sha256"), f"candidate {name}")
        size = evidence.get("size_bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"successful resource row has an invalid {name} size")
        if verify_files:
            verify_file_evidence(dict(evidence))
    if files["weights_header"].get("purpose") != "quantized_weights_c_header":
        raise ValueError("resource weights header has an invalid purpose")
    if (
        files["firmware_image"].get("purpose") != "flashable_firmware_identity"
        or files["firmware_image"].get("format") != "intel_hex"
        or files["firmware_image"].get("reproducible") is not True
    ):
        raise ValueError("resource firmware image identity is invalid")
    if (
        files["diagnostic_elf"].get("purpose")
        != "section_symbol_and_stack_diagnostics"
        or files["diagnostic_elf"].get("reproducible") is not False
    ):
        raise ValueError("resource diagnostic ELF semantics are invalid")
    if not all(name in row for name in ("parameters", "resources", "estimates")):
        raise ValueError("successful resource row is missing resource measurements")
    resources = row["resources"]
    estimates = row["estimates"]
    if (
        not isinstance(row["parameters"], int)
        or isinstance(row["parameters"], bool)
        or row["parameters"] <= 0
        or not isinstance(resources, Mapping)
        or not isinstance(estimates, Mapping)
    ):
        raise ValueError("successful resource row has invalid resource measurements")
    flash = resources.get("flash")
    ram = resources.get("ram")
    if (
        not isinstance(flash, Mapping)
        or "used_bytes" not in flash
        or not isinstance(ram, Mapping)
        or "static_used_bytes" not in ram
        or "macs_per_decision" not in estimates
        or "inference_scratch_bytes_estimate" not in estimates
    ):
        raise ValueError("successful resource row has incomplete resource measurements")
    budget = int(report["flash_layout_contract"]["release_budget_bytes"])
    if flash["used_bytes"] > budget or row.get("release_budget_fit") is not True:
        raise ValueError("successful resource row exceeds its Flash release budget")
    io_contract = _validate_model_io(
        contract["model_io_contract"], "candidate resource row"
    )
    shape = row["shape"]
    shape_io = {"hidden_state_dim": "hidden_dim", "message_dim": "message_dim"}
    if any(
        int(io_contract.get(io_name, -1)) != int(shape[shape_name])
        for io_name, shape_name in shape_io.items()
    ):
        raise ValueError("candidate shape and I/O contract disagree")
    return dict(row)


def resource_rows(
    report: Mapping[str, object], *, verify_files: bool = False
) -> dict[tuple[int, ...], dict]:
    """Index successful rows only after validating their full artifact identity."""

    _validate_report_contract(report)
    output = {}
    for row in report.get("candidates", []):
        if not isinstance(row, Mapping):
            raise ValueError("resource report candidate rows must be JSON objects")
        if row.get("build_passed") is not None and not isinstance(
            row.get("build_passed"), bool
        ):
            raise ValueError("resource row build_passed must be boolean or null")
        if not row.get("build_passed"):
            continue
        validated = _validate_candidate_row(report, row, verify_files=verify_files)
        key = _shape_key(validated["shape"])
        if key in output:
            raise ValueError("resource report has duplicate successful rows for one shape")
        output[key] = validated
    return output


def load_resource_report(
    path: str | Path,
) -> tuple[dict[tuple[int, ...], dict], dict[str, object]]:
    """Load, validate and fingerprint one capacity report for a quality join."""

    report_path = Path(path).resolve()
    payload = report_path.read_bytes()
    report = json.loads(payload)
    if not isinstance(report, Mapping):
        raise ValueError("resource report root must be a JSON object")
    flash_layout = report.get("flash_layout_contract")
    if isinstance(flash_layout, Mapping):
        for name in ("layout_manifest", "acceptance_tool"):
            evidence = flash_layout.get(name)
            if isinstance(evidence, Mapping):
                verify_file_evidence(dict(evidence))
    rows = resource_rows(report, verify_files=True)
    provenance = {
        "path": str(report_path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "schema": report["schema"],
        "schema_version": report["schema_version"],
        "resolved_config_sha256": report["resolved_config_sha256"],
        "deployment_config_sha256": report["deployment_config_sha256"],
        "quantization_contract": report["contract"],
        "kernel": report["kernel"],
        "cmsis_output_tile": report["cmsis_output_tile"],
        "cmsis_message_batch": report["cmsis_message_batch"],
        "build_source_snapshot_sha256": report["build_source_snapshot"]["sha256"],
        "flash_layout_contract_sha256": report["flash_layout_contract"][
            "contract_sha256"
        ],
    }
    return rows, provenance


def validate_structural_resource_join(
    quality_contract: Mapping[str, object],
    resource: Mapping[str, object],
    provenance: Mapping[str, object] | None,
) -> dict[str, object]:
    """Validate an explicitly unbound structural resource join.

    This API checks shape/config/kernel/report structure only.  Its result is
    not evidence-bearing and must not be used as a quality/resource Pareto
    claim without a separate checkpoint-bound join.
    """

    validate_quality_contract(quality_contract)
    resource_contract = resource.get("deployment_contract")
    if not isinstance(resource_contract, Mapping):
        raise ValueError("resource join requires the resource deployment contract")
    join_fields = (
        "deployment_config_sha256",
        "quantization_contract",
        "quantization_runtime_contract",
        "role_contract",
        "model_io_contract",
    )
    for name in join_fields:
        if quality_contract.get(name) != resource_contract.get(name):
            raise ValueError(f"quality/resource deployment {name} mismatch")
    if not isinstance(provenance, Mapping):
        raise ValueError("resource join requires report path and SHA provenance")
    report_path = provenance.get("path")
    if not isinstance(report_path, str) or not report_path:
        raise ValueError("resource report provenance is missing its path")
    _require_sha256(provenance.get("sha256"), "file provenance")
    provenance_fields = {
        "resolved_config_sha256": "resolved_config_sha256",
        "quantization_contract": "quantization_contract",
        "kernel": "kernel",
        "cmsis_output_tile": "cmsis_output_tile",
        "cmsis_message_batch": "cmsis_message_batch",
    }
    if any(
        provenance.get(name) != resource_contract.get(contract_name)
        for name, contract_name in provenance_fields.items()
    ):
        raise ValueError("resource report provenance disagrees with its candidate")
    if resource_contract.get("kernel") not in quality_contract["compatible_kernels"]:
        raise ValueError("quality contract does not support the resource kernel")
    return dict(resource_contract)


def validate_resource_join(
    quality_contract: Mapping[str, object],
    resource: Mapping[str, object],
    provenance: Mapping[str, object] | None,
    *,
    quality_checkpoint_sha256s: Iterable[object] | None = None,
) -> dict[str, object]:
    """Validate an evidence-bearing quality/resource join.

    A resource row can participate in an evidence-bearing quality/resource
    comparison only when its firmware weight source is a QAT checkpoint whose
    SHA is one of the independently validated quality evidence checkpoints.
    Contract-only historical callers must use
    :func:`validate_structural_resource_join` explicitly.
    """

    if quality_checkpoint_sha256s is None:
        raise ValueError(
            "evidence-bearing resource join requires quality checkpoint evidence"
        )
    checkpoint_sha256s = {
        _require_sha256(value, "quality checkpoint")
        for value in quality_checkpoint_sha256s
    }
    if not checkpoint_sha256s:
        raise ValueError(
            "evidence-bearing resource join requires quality checkpoint evidence"
        )
    resource_contract = validate_structural_resource_join(
        quality_contract, resource, provenance
    )
    weight_source = resource.get("weight_source")
    if not isinstance(weight_source, Mapping):
        raise ValueError("evidence-bearing resource join requires a weight source")
    if weight_source.get("kind") != "qat_checkpoint":
        raise ValueError(
            "evidence-bearing resource join requires a QAT checkpoint weight source"
        )
    resource_checkpoint_sha256 = _require_sha256(
        weight_source.get("checkpoint_sha256"),
        "resource checkpoint",
    )
    if resource_checkpoint_sha256 not in checkpoint_sha256s:
        raise ValueError(
            "resource QAT checkpoint SHA is absent from quality evidence"
        )
    return resource_contract


__all__ = [
    "RESOURCE_KERNELS",
    "load_resource_report",
    "quality_deployment_contract",
    "resource_rows",
    "validate_quality_contract",
    "validate_quality_contracts",
    "validate_resource_join",
    "validate_structural_resource_join",
]
