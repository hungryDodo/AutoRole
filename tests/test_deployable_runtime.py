from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from autorole.train.deployable_runtime import (
    load_deployable_runtime_report,
    validate_deployable_runtime_join,
)
from autorole.utils.provenance import file_evidence


ARTIFACT_SHA = "a" * 64
FIRMWARE_SHA = "b" * 64
GRAPH_SHA = "c" * 64


def _resource() -> dict:
    return {
        "artifact_identity_sha256": ARTIFACT_SHA,
        "artifact_files": {"firmware_image": {"sha256": FIRMWARE_SHA}},
        "deployment_contract": {
            "kernel": "cmsis_s8_s32_tile",
            "cmsis_output_tile": 16,
            "cmsis_message_batch": 2,
            "model_io_contract": {
                "role_mode": "continuous",
                "mailbox_schema_version": 1,
                "mailbox_slot_order": "sender_id_ascending_compact_v1",
                "mailbox_link_mode": "firmware_constant_q7_127",
                "message_dim": 8,
                "max_mailbox_neighbors": 6,
                "meta_dim": 4,
            },
            "role_contract": {
                "action_decoder_contract": "continuous_q7_role_decoder_v1"
            },
            "quantization_contract": "continuous_q7_v2",
            "quantization_runtime_contract": {"task_output_scale_log2": 0},
        },
        "estimates": {
            "deploy_graph_hash": GRAPH_SHA,
            "activation_workspace_bytes_estimate": 572,
            "cmsis_accumulator_scratch_bytes": 128,
        },
        "schedule": {
            "base_period_ms": 20,
            "inference_stride": 1,
            "communication_rounds": 1,
            "firmware_node_id": 3,
        },
    }


def _report(
    tmp_path: Path,
    *,
    paper_eligible: bool = True,
    raw_role_mode: str = "continuous",
    declared_role_mode: str = "continuous",
    raw_quant: str | None = None,
    declared_quant: str | None = None,
    raw_task_scale_log2: int = 0,
    declared_task_scale_log2: int = 0,
    include_raw_quant: bool = True,
    include_declared_quant: bool = True,
) -> Path:
    if raw_quant is None:
        raw_quant = (
            "continuous_q7_v2" if raw_role_mode == "continuous" else "legacy_q7_v1"
        )
    if declared_quant is None:
        declared_quant = (
            "continuous_q7_v2"
            if declared_role_mode == "continuous"
            else "legacy_q7_v1"
        )
    raw_role_action_contract = (
        "continuous_q7_role_decoder_v1"
        if raw_role_mode == "continuous"
        else "legacy_q8_role_table_v1"
    )
    declared_role_action_contract = (
        "continuous_q7_role_decoder_v1"
        if declared_role_mode == "continuous"
        else "legacy_q8_role_table_v1"
    )
    raw = tmp_path / "board-runtime.jsonl"
    raw_quant_fields = (
        f"quant={raw_quant} task_scale_log2={raw_task_scale_log2} "
        if include_raw_quant
        else ""
    )
    raw.write_text(
        "\n".join(
            json.dumps({"line": line})
            for line in (
                f"AR1 BOOT node=3 {raw_quant_fields}role_mode={raw_role_mode} "
                f"role_action_contract={raw_role_action_contract} mailbox_schema=1 "
                "mailbox_slot_order=sender_id_ascending_compact_v1 "
                "mailbox_link_mode=firmware_constant_q7_127 "
                "message_dim=8 max_neighbors=6 meta_dim=4 cycle_hz=32768 "
                "profile_hz=64000000 base_ms=20 "
                "inference_stride=1 kernel=cmsis_s8_s32_tile kernel_scratch=128 "
                "activation_workspace=572 cmsis_tile=16 cmsis_message_batch=2",
                "AR1 STEP node=3 seq=1 neighbors=0 cycles=6400",
                "AR1 MEM node=3 stack_free=800,500,400,300,1900 "
                "stack_size=1024,1536,1024,1024,4096",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    payload = {
        "schema": "autorole.deployable-runtime-series",
        "schema_version": 1,
        "paper_eligible": paper_eligible,
        "measurements": [
            {
                "resource_artifact_identity_sha256": ARTIFACT_SHA,
                "firmware_image_sha256": FIRMWARE_SHA,
                "deploy_graph_hash": GRAPH_SHA,
                "kernel": "cmsis_s8_s32_tile",
                "cmsis_output_tile": 16,
                "cmsis_message_batch": 2,
                "board": {
                    "target": "nrf52840dk/nrf52840",
                    "node_id": 3,
                    "hardware_uid": "001050299869",
                },
                "raw_trace": file_evidence(
                    raw,
                    purpose="board_runtime_jsonl",
                    reproducible=False,
                ),
                "workload": {
                    "topology": "isolated_no_neighbor",
                    "inference_stride": 1,
                    "communication_rounds": 1,
                    "step_count": 1,
                    "base_period_ms": 20,
                    "neighbor_histogram": {"0": 1},
                },
                "boot_contract": {
                    "role_mode": declared_role_mode,
                    "role_action_contract": declared_role_action_contract,
                    "mailbox_schema_version": 1,
                    "mailbox_slot_order": "sender_id_ascending_compact_v1",
                    "mailbox_link_mode": "firmware_constant_q7_127",
                    "message_dim": 8,
                    "max_mailbox_neighbors": 6,
                    "meta_dim": 4,
                    "cycle_hz": 32_768,
                    "profile_hz": 64_000_000,
                    "activation_workspace_bytes": 572,
                    "kernel_scratch_bytes": 128,
                    **(
                        {
                            "quantization_contract": declared_quant,
                            "task_output_scale_log2": declared_task_scale_log2,
                        }
                        if include_declared_quant
                        else {}
                    ),
                },
                "metrics": {
                    "latency_us_p50": 100.0,
                    "latency_us_p95": 100.0,
                    "latency_us_max": 100.0,
                    "minimum_stack_free_by_thread_bytes": {
                        "sensor": 800,
                        "inference": 500,
                        "radio": 400,
                        "scheduler": 300,
                        "main": 1900,
                    },
                    "stack_size_by_thread_bytes": {
                        "sensor": 1024,
                        "inference": 1536,
                        "radio": 1024,
                        "scheduler": 1024,
                        "main": 4096,
                    },
                },
            }
        ],
    }
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_runtime_report_joins_exact_artifact_graph_kernel_and_workload(tmp_path: Path):
    path = _report(tmp_path)
    rows, provenance = load_deployable_runtime_report(path)

    joined = validate_deployable_runtime_join(
        _resource(), rows[ARTIFACT_SHA], provenance
    )

    assert joined["metrics"]["latency_us_p95"] == 100.0
    assert joined["metrics"]["stack_highwater_by_thread_bytes"] == {
        "sensor": 224,
        "inference": 1036,
        "radio": 624,
        "scheduler": 724,
        "main": 2196,
    }
    assert joined["raw_trace"]["sha256"] == rows[ARTIFACT_SHA]["raw_trace"]["sha256"]
    assert provenance["paper_eligible"] is True


def test_runtime_join_rejects_resource_built_for_another_node(tmp_path: Path):
    rows, provenance = load_deployable_runtime_report(_report(tmp_path))
    resource = _resource()
    resource["schedule"]["firmware_node_id"] = 0

    with pytest.raises(ValueError, match="firmware node"):
        validate_deployable_runtime_join(resource, rows[ARTIFACT_SHA], provenance)


def test_runtime_loader_rejects_raw_and_declared_role_mode_mismatch(tmp_path: Path):
    with pytest.raises(ValueError, match="BOOT contract"):
        load_deployable_runtime_report(
            _report(tmp_path, raw_role_mode="legacy_discrete")
        )


def test_runtime_join_rejects_legacy_boot_for_continuous_resource(tmp_path: Path):
    rows, provenance = load_deployable_runtime_report(
        _report(
            tmp_path,
            raw_role_mode="legacy_discrete",
            declared_role_mode="legacy_discrete",
            raw_quant="legacy_q7_v1",
            declared_quant="legacy_q7_v1",
        )
    )

    with pytest.raises(ValueError, match="role mode"):
        validate_deployable_runtime_join(_resource(), rows[ARTIFACT_SHA], provenance)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_raw_quant": False},
        {"include_declared_quant": False},
        {"raw_quant": "bogus"},
        {"raw_task_scale_log2": 999},
        {"declared_quant": "legacy_q7_v1"},
        {"declared_task_scale_log2": 1},
    ],
)
def test_runtime_loader_rejects_old_or_inconsistent_quantization_evidence(
    tmp_path: Path, kwargs: dict
) -> None:
    with pytest.raises(ValueError, match="quant|task|BOOT contract"):
        load_deployable_runtime_report(_report(tmp_path, **kwargs))


def test_runtime_join_rejects_resource_quantization_mismatch(tmp_path: Path) -> None:
    rows, provenance = load_deployable_runtime_report(_report(tmp_path))
    resource = _resource()
    resource["deployment_contract"]["quantization_contract"] = "legacy_q7_v1"
    with pytest.raises(ValueError, match="quantization"):
        validate_deployable_runtime_join(resource, rows[ARTIFACT_SHA], provenance)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("resource_artifact_identity_sha256", "d" * 64, "artifact identity"),
        ("firmware_image_sha256", "d" * 64, "firmware image"),
        ("deploy_graph_hash", "d" * 64, "graph hash"),
        ("kernel", "scalar_q7", "kernel"),
        ("cmsis_output_tile", 8, "tile"),
        ("cmsis_message_batch", 1, "message batch"),
    ],
)
def test_runtime_join_rejects_changed_deployment_identity(
    tmp_path: Path, field: str, value: object, message: str
):
    rows, provenance = load_deployable_runtime_report(_report(tmp_path))
    changed = deepcopy(rows[ARTIFACT_SHA])
    changed[field] = value

    with pytest.raises(ValueError, match=message):
        validate_deployable_runtime_join(_resource(), changed, provenance)


def test_runtime_loader_rejects_changed_raw_trace(tmp_path: Path):
    path = _report(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    Path(payload["measurements"][0]["raw_trace"]["path"]).write_text(
        "changed\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="size changed|SHA-256 changed"):
        load_deployable_runtime_report(path)


def test_provisional_runtime_fails_closed_by_default(tmp_path: Path):
    path = _report(tmp_path, paper_eligible=False)

    with pytest.raises(ValueError, match="provisional"):
        load_deployable_runtime_report(path)
    rows, provenance = load_deployable_runtime_report(path, allow_provisional=True)
    assert rows[ARTIFACT_SHA]["paper_eligible"] is False
    assert provenance["paper_eligible"] is False

    changed = deepcopy(rows[ARTIFACT_SHA])
    changed["paper_eligible"] = True
    with pytest.raises(ValueError, match="eligibility disagrees"):
        validate_deployable_runtime_join(_resource(), changed, provenance)


def test_runtime_join_cannot_bypass_full_measurement_validation() -> None:
    minimal = {
        "resource_artifact_identity_sha256": ARTIFACT_SHA,
        "firmware_image_sha256": FIRMWARE_SHA,
        "deploy_graph_hash": GRAPH_SHA,
        "kernel": "cmsis_s8_s32_tile",
        "cmsis_output_tile": 16,
        "cmsis_message_batch": 2,
        "paper_eligible": True,
    }
    provenance = {
        "path": "/tmp/not-used.json",
        "sha256": "e" * 64,
        "paper_eligible": True,
    }

    with pytest.raises(ValueError, match="board identity"):
        validate_deployable_runtime_join(_resource(), minimal, provenance)


def test_runtime_loader_recomputes_step_count_from_raw(tmp_path: Path):
    path = _report(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["measurements"][0]["workload"]["step_count"] = 2
    payload["measurements"][0]["workload"]["neighbor_histogram"] = {"0": 2}
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="STEP count"):
        load_deployable_runtime_report(path)


def test_runtime_join_rejects_resource_schedule_drift(tmp_path: Path):
    rows, provenance = load_deployable_runtime_report(_report(tmp_path))
    resource = deepcopy(_resource())
    resource["schedule"]["inference_stride"] = 2

    with pytest.raises(ValueError, match="workload schedule"):
        validate_deployable_runtime_join(resource, rows[ARTIFACT_SHA], provenance)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("communication_rounds", 2),
        ("topology", "ring"),
    ],
)
def test_paper_runtime_rejects_unobserved_network_scope(
    tmp_path: Path, field: str, value: object
):
    path = _report(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["measurements"][0]["workload"][field] = value
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="one local inference in an isolated topology"):
        load_deployable_runtime_report(path)
