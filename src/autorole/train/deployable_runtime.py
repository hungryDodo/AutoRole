"""Artifact-bound board latency and stack evidence for deployable candidates."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from autorole.train.deployable_contracts import RESOURCE_KERNELS
from autorole.hardware.boot_contract import validate_boot_quantization
from autorole.hardware.profile_summary import summarize_profile_jsonl
from autorole.utils.provenance import verify_file_evidence


_ROLE_MODES = frozenset({"continuous", "legacy_discrete"})
_MAILBOX_SLOT_ORDER = "sender_id_ascending_compact_v1"
_MAILBOX_LINK_MODE = "firmware_constant_q7_127"


def _sha256(value: object, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return text


def _positive_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _nonnegative_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _finite_positive(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return number


def _role_mode(value: object, label: str) -> str:
    if value not in _ROLE_MODES:
        raise ValueError(f"{label} must be a canonical role mode")
    return str(value)


def _thread_bytes(value: object, label: str) -> dict[str, int]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} must be a non-empty mapping")
    output = {}
    for name, amount in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} has an invalid thread name")
        output[name] = _nonnegative_integer(amount, f"{label}.{name}")
    return output


def _neighbor_histogram(value: object) -> dict[str, int]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("runtime neighbor histogram must be a non-empty mapping")
    output = {}
    for neighbors, count in value.items():
        try:
            neighbor_count = int(neighbors)
        except (TypeError, ValueError) as exc:
            raise ValueError("runtime neighbor histogram keys must be integers") from exc
        if neighbor_count < 0:
            raise ValueError("runtime neighbor histogram keys must be non-negative")
        output[str(neighbor_count)] = _positive_integer(
            count, f"runtime neighbor histogram[{neighbor_count}]"
        )
    return dict(sorted(output.items(), key=lambda item: int(item[0])))


def _validate_measurement(row: Mapping[str, object], *, paper_eligible: bool) -> dict:
    artifact_sha = _sha256(
        row.get("resource_artifact_identity_sha256"), "resource artifact identity"
    )
    firmware_sha = _sha256(row.get("firmware_image_sha256"), "firmware image")
    graph_sha = _sha256(row.get("deploy_graph_hash"), "deploy graph hash")
    kernel = row.get("kernel")
    if kernel not in RESOURCE_KERNELS:
        raise ValueError("runtime measurement has an unsupported kernel")
    tile = row.get("cmsis_output_tile")
    batch = _positive_integer(row.get("cmsis_message_batch"), "CMSIS message batch")
    if kernel == "cmsis_s8_s32_tile":
        tile = _positive_integer(tile, "CMSIS output tile")
    elif tile is not None or batch != 1:
        raise ValueError("non-CMSIS runtime measurement must use tile=null and batch=1")

    board = row.get("board")
    if (
        not isinstance(board, Mapping)
        or not str(board.get("target", "")).strip()
        or not str(board.get("hardware_uid", "")).strip()
        or isinstance(board.get("node_id"), bool)
        or not isinstance(board.get("node_id"), int)
    ):
        raise ValueError("runtime measurement is missing exact board identity")

    raw_trace = row.get("raw_trace")
    if not isinstance(raw_trace, Mapping):
        raise ValueError("runtime measurement is missing raw trace evidence")
    raw_trace = dict(raw_trace)
    verify_file_evidence(raw_trace)
    if raw_trace.get("purpose") != "board_runtime_jsonl":
        raise ValueError("runtime raw trace has an invalid purpose")

    workload = row.get("workload")
    if not isinstance(workload, Mapping):
        raise ValueError("runtime measurement is missing its workload contract")
    topology = workload.get("topology")
    if not isinstance(topology, str) or not topology:
        raise ValueError("runtime workload topology must be explicit")
    validated_workload = {
        **dict(workload),
        "topology": topology,
        "inference_stride": _positive_integer(
            workload.get("inference_stride"), "runtime inference stride"
        ),
        "communication_rounds": _positive_integer(
            workload.get("communication_rounds"), "runtime communication rounds"
        ),
        "step_count": _positive_integer(
            workload.get("step_count"), "runtime step count"
        ),
        "base_period_ms": _positive_integer(
            workload.get("base_period_ms"), "runtime base period"
        ),
        "neighbor_histogram": _neighbor_histogram(
            workload.get("neighbor_histogram")
        ),
    }
    if paper_eligible and (
        validated_workload["communication_rounds"] != 1
        or validated_workload["topology"] != "isolated_no_neighbor"
        or validated_workload["neighbor_histogram"]
        != {"0": validated_workload["step_count"]}
    ):
        raise ValueError(
            "paper-eligible runtime currently covers one local inference in an isolated topology"
        )

    boot = row.get("boot_contract")
    if not isinstance(boot, Mapping):
        raise ValueError("runtime measurement is missing its boot contract")
    validated_boot = {
        **dict(boot),
        "role_mode": _role_mode(boot.get("role_mode"), "runtime BOOT role_mode"),
        "cycle_hz": _positive_integer(boot.get("cycle_hz"), "runtime cycle_hz"),
        "profile_hz": _positive_integer(boot.get("profile_hz"), "runtime profile_hz"),
        "activation_workspace_bytes": _nonnegative_integer(
            boot.get("activation_workspace_bytes"), "activation workspace"
        ),
        "kernel_scratch_bytes": _nonnegative_integer(
            boot.get("kernel_scratch_bytes"), "kernel scratch"
        ),
        "role_action_contract": boot.get("role_action_contract"),
        "mailbox_schema_version": _positive_integer(
            boot.get("mailbox_schema_version"), "mailbox schema"
        ),
        "mailbox_slot_order": boot.get("mailbox_slot_order"),
        "mailbox_link_mode": boot.get("mailbox_link_mode"),
        "message_dim": _positive_integer(boot.get("message_dim"), "message dimension"),
        "max_mailbox_neighbors": _positive_integer(
            boot.get("max_mailbox_neighbors"), "mailbox neighbor capacity"
        ),
        "meta_dim": _positive_integer(boot.get("meta_dim"), "mailbox metadata dimension"),
        "quantization_contract": boot.get("quantization_contract"),
        "task_output_scale_log2": boot.get("task_output_scale_log2"),
    }
    validated_boot["quantization_contract"], validated_boot[
        "task_output_scale_log2"
    ] = validate_boot_quantization(
        validated_boot["quantization_contract"],
        validated_boot["role_mode"],
        validated_boot["task_output_scale_log2"],
    )
    if validated_boot["mailbox_slot_order"] != _MAILBOX_SLOT_ORDER:
        raise ValueError("runtime BOOT has an unsupported mailbox slot order")
    if validated_boot["mailbox_link_mode"] != _MAILBOX_LINK_MODE:
        raise ValueError("runtime BOOT has an undeployable mailbox link mode")

    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("runtime measurement is missing metrics")
    p50 = _finite_positive(metrics.get("latency_us_p50"), "latency_us_p50")
    p95 = _finite_positive(metrics.get("latency_us_p95"), "latency_us_p95")
    maximum = _finite_positive(metrics.get("latency_us_max"), "latency_us_max")
    if not p50 <= p95 <= maximum:
        raise ValueError("runtime latency percentiles are not ordered")
    free = _thread_bytes(
        metrics.get("minimum_stack_free_by_thread_bytes"),
        "minimum stack free",
    )
    sizes = _thread_bytes(
        metrics.get("stack_size_by_thread_bytes"),
        "stack size",
    )
    if free.keys() != sizes.keys() or any(free[name] > sizes[name] for name in free):
        raise ValueError("runtime stack free/size mappings are inconsistent")
    validated_metrics = {
        "latency_us_p50": p50,
        "latency_us_p95": p95,
        "latency_us_max": maximum,
        "minimum_stack_free_by_thread_bytes": free,
        "stack_size_by_thread_bytes": sizes,
        "stack_highwater_by_thread_bytes": {
            name: sizes[name] - free[name] for name in free
        },
    }
    profile = summarize_profile_jsonl(raw_trace["path"])
    node_key = str(board["node_id"])
    if profile["coverage"]["observed_nodes"] != [board["node_id"]]:
        raise ValueError("runtime raw trace must contain exactly the declared board node")
    node_profile = profile["nodes"].get(node_key)
    if not isinstance(node_profile, Mapping) or node_profile.get("boot_count", 0) < 1:
        raise ValueError("runtime raw trace is missing the declared node BOOT")
    raw_boot = node_profile.get("boot_contract")
    required_boot = {
        "role_mode": validated_boot["role_mode"],
        "cycle_hz": validated_boot["cycle_hz"],
        "profile_hz": validated_boot["profile_hz"],
        "base_ms": validated_workload["base_period_ms"],
        "inference_stride": validated_workload["inference_stride"],
        "kernel": kernel,
        "kernel_scratch": validated_boot["kernel_scratch_bytes"],
        "activation_workspace": validated_boot["activation_workspace_bytes"],
        "cmsis_message_batch": batch,
        "role_action_contract": validated_boot["role_action_contract"],
        "mailbox_schema": validated_boot["mailbox_schema_version"],
        "mailbox_slot_order": validated_boot["mailbox_slot_order"],
        "mailbox_link_mode": validated_boot["mailbox_link_mode"],
        "message_dim": validated_boot["message_dim"],
        "max_neighbors": validated_boot["max_mailbox_neighbors"],
        "meta_dim": validated_boot["meta_dim"],
        "quant": validated_boot["quantization_contract"],
        "task_scale_log2": validated_boot["task_output_scale_log2"],
    }
    if kernel == "cmsis_s8_s32_tile":
        required_boot["cmsis_tile"] = int(tile)
    if not isinstance(raw_boot, Mapping) or any(
        raw_boot.get(name) != value for name, value in required_boot.items()
    ):
        raise ValueError("runtime BOOT contract disagrees with the declared runtime")
    raw_step = node_profile["step"]
    if raw_step["count"] != validated_workload["step_count"]:
        raise ValueError("runtime STEP count disagrees with the workload")
    if raw_step["neighbors"]["histogram"] != validated_workload["neighbor_histogram"]:
        raise ValueError("runtime neighbor histogram disagrees with the workload")
    cycle_stats = raw_step["cycles"]
    derived_latency = {
        "latency_us_p50": float(cycle_stats["p50"]) * 1e6 / validated_boot["profile_hz"],
        "latency_us_p95": float(cycle_stats["p95"]) * 1e6 / validated_boot["profile_hz"],
        "latency_us_max": float(cycle_stats["max"]) * 1e6 / validated_boot["profile_hz"],
    }
    if any(
        not math.isclose(validated_metrics[name], value, rel_tol=1e-9, abs_tol=1e-9)
        for name, value in derived_latency.items()
    ):
        raise ValueError("runtime latency metrics disagree with raw STEP cycles")
    raw_mem = node_profile["mem"]
    if (
        raw_mem["minimum_stack_free_by_thread"] != free
        or raw_mem["stack_size_by_thread"] != sizes
    ):
        raise ValueError("runtime stack metrics disagree with raw MEM telemetry")
    return {
        **dict(row),
        "resource_artifact_identity_sha256": artifact_sha,
        "firmware_image_sha256": firmware_sha,
        "deploy_graph_hash": graph_sha,
        "kernel": kernel,
        "cmsis_output_tile": tile,
        "cmsis_message_batch": batch,
        "board": dict(board),
        "raw_trace": raw_trace,
        "workload": validated_workload,
        "boot_contract": validated_boot,
        "metrics": validated_metrics,
        "paper_eligible": paper_eligible,
    }


def load_deployable_runtime_report(
    path: str | Path, *, allow_provisional: bool = False
) -> tuple[dict[str, dict], dict]:
    source = Path(path).resolve()
    payload_bytes = source.read_bytes()
    payload = json.loads(payload_bytes)
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != "autorole.deployable-runtime-series"
        or payload.get("schema_version") != 1
    ):
        raise ValueError("unsupported deployable-runtime report schema")
    paper_eligible = payload.get("paper_eligible") is True
    if not paper_eligible and not allow_provisional:
        raise ValueError("deployable-runtime report is provisional")
    rows = payload.get("measurements")
    if not isinstance(rows, list) or not rows:
        raise ValueError("deployable-runtime report has no measurements")
    indexed: dict[str, dict] = {}
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ValueError("runtime measurement must be a mapping")
        row = _validate_measurement(raw, paper_eligible=paper_eligible)
        key = row["resource_artifact_identity_sha256"]
        if key in indexed:
            raise ValueError("duplicate runtime measurement for one resource artifact")
        indexed[key] = row
    provenance = {
        "path": str(source),
        "sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "paper_eligible": paper_eligible,
        "measurement_count": len(indexed),
    }
    return indexed, provenance


def validate_deployable_runtime_join(
    resource: Mapping[str, object],
    measurement: Mapping[str, object],
    report_provenance: Mapping[str, object] | None,
) -> dict:
    if not report_provenance or not report_provenance.get("path"):
        raise ValueError("runtime join requires report path and SHA provenance")
    _sha256(report_provenance.get("sha256"), "runtime report")
    if measurement.get("paper_eligible") is not report_provenance.get(
        "paper_eligible"
    ):
        raise ValueError("runtime measurement eligibility disagrees with its report")
    if measurement.get("resource_artifact_identity_sha256") != resource.get(
        "artifact_identity_sha256"
    ):
        raise ValueError("runtime and resource artifact identity SHA disagree")
    firmware = resource.get("artifact_files", {}).get("firmware_image", {})
    if measurement.get("firmware_image_sha256") != firmware.get("sha256"):
        raise ValueError("runtime and resource firmware image SHA disagree")
    estimates = resource.get("estimates", {})
    if measurement.get("deploy_graph_hash") != estimates.get("deploy_graph_hash"):
        raise ValueError("runtime and resource deploy graph hash disagree")
    contract = resource.get("deployment_contract", {})
    checks = (
        ("kernel", "kernel"),
        ("cmsis_output_tile", "output tile"),
        ("cmsis_message_batch", "message batch"),
    )
    for field, label in checks:
        if measurement.get(field) != contract.get(field):
            raise ValueError(f"runtime and resource {label} disagree")
    validated = _validate_measurement(
        measurement,
        paper_eligible=report_provenance.get("paper_eligible") is True,
    )
    boot = validated.get("boot_contract", {})
    model_io = contract.get("model_io_contract")
    if not isinstance(model_io, Mapping):
        raise ValueError("resource deployment contract is missing model I/O identity")
    resource_role_mode = _role_mode(
        model_io.get("role_mode"), "resource role mode"
    )
    if boot.get("role_mode") != resource_role_mode:
        raise ValueError("runtime BOOT and resource role mode disagree")
    resource_quant = contract.get("quantization_contract")
    resource_quant_runtime = contract.get("quantization_runtime_contract")
    if not isinstance(resource_quant_runtime, Mapping):
        raise ValueError("resource deployment contract is missing quantization runtime identity")
    resource_quant, resource_task_scale = validate_boot_quantization(
        resource_quant,
        resource_role_mode,
        resource_quant_runtime.get("task_output_scale_log2"),
    )
    if (
        boot.get("quantization_contract") != resource_quant
        or boot.get("task_output_scale_log2") != resource_task_scale
    ):
        raise ValueError("runtime BOOT and resource quantization contract disagree")
    required_mailbox = {
        "mailbox_schema_version": model_io.get("mailbox_schema_version"),
        "mailbox_slot_order": model_io.get("mailbox_slot_order"),
        "mailbox_link_mode": model_io.get("mailbox_link_mode"),
        "message_dim": model_io.get("message_dim"),
        "max_mailbox_neighbors": model_io.get("max_mailbox_neighbors"),
        "meta_dim": model_io.get("meta_dim"),
    }
    if any(boot.get(name) != value for name, value in required_mailbox.items()):
        raise ValueError("runtime BOOT and resource mailbox contract disagree")
    role_contract = contract.get("role_contract")
    if not isinstance(role_contract, Mapping) or boot.get("role_action_contract") != role_contract.get(
        "action_decoder_contract"
    ):
        raise ValueError("runtime BOOT and resource role action contract disagree")
    if boot.get("activation_workspace_bytes") != estimates.get(
        "activation_workspace_bytes_estimate"
    ):
        raise ValueError("runtime activation workspace disagrees with the memory plan")
    if boot.get("kernel_scratch_bytes") != estimates.get(
        "cmsis_accumulator_scratch_bytes"
    ):
        raise ValueError("runtime kernel scratch disagrees with the memory plan")
    schedule = resource.get("schedule")
    workload = validated["workload"]
    if not isinstance(schedule, Mapping) or any(
        workload[name] != schedule[name]
        for name in ("base_period_ms", "inference_stride", "communication_rounds")
    ):
        raise ValueError("runtime workload schedule disagrees with the resource artifact")
    firmware_node_id = schedule.get("firmware_node_id")
    if firmware_node_id is not None and firmware_node_id != validated["board"]["node_id"]:
        raise ValueError("runtime board and resource firmware node ID disagree")
    return validated


__all__ = [
    "load_deployable_runtime_report",
    "validate_deployable_runtime_join",
]
