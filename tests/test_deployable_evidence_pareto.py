from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from autorole.train.deployable_profile import (
    DeployableCandidate,
    load_resource_report,
    pareto_names,
    summarize_candidate,
)
from autorole.train.deployable_runtime import load_deployable_runtime_report
from autorole.utils.provenance import file_evidence
from deployable_profile_fixtures import (
    paper_energy_fixture,
    quality_run,
    resource_fixture,
)


def test_runtime_join_keeps_sram_components_separate_and_adds_latency_axis(
    tmp_path: Path,
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, resource, resource_path = resource_fixture(tmp_path, candidate)
    _, resource_provenance = load_resource_report(resource_path)
    estimates = resource["estimates"]
    raw = tmp_path / "runtime.jsonl"
    raw.write_text(
        "\n".join(
            json.dumps({"line": line})
            for line in (
                "AR1 BOOT node=3 cycle_hz=32768 profile_hz=64000000 "
                f"base_ms={resource['schedule']['base_period_ms']} "
                f"inference_stride={resource['schedule']['inference_stride']} "
                f"kernel={resource['deployment_contract']['kernel']} "
                f"kernel_scratch={estimates['cmsis_accumulator_scratch_bytes']} "
                f"activation_workspace={estimates['activation_workspace_bytes_estimate']} "
                "cmsis_message_batch=1",
                "AR1 STEP node=3 seq=1 neighbors=0 cycles=6400",
                "AR1 MEM node=3 stack_free=800,500,400,300,1900 "
                "stack_size=1024,1536,1024,1024,4096",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    runtime = {
        "resource_artifact_identity_sha256": resource["artifact_identity_sha256"],
        "firmware_image_sha256": resource["artifact_files"]["firmware_image"][
            "sha256"
        ],
        "deploy_graph_hash": estimates["deploy_graph_hash"],
        "kernel": resource["deployment_contract"]["kernel"],
        "cmsis_output_tile": resource["deployment_contract"]["cmsis_output_tile"],
        "cmsis_message_batch": resource["deployment_contract"]["cmsis_message_batch"],
        "board": {
            "target": "nrf52840dk/nrf52840",
            "node_id": 3,
            "hardware_uid": "001050299869",
        },
        "raw_trace": file_evidence(
            raw, purpose="board_runtime_jsonl", reproducible=False
        ),
        "workload": {
            "topology": "isolated_no_neighbor",
            "inference_stride": resource["schedule"]["inference_stride"],
            "communication_rounds": resource["schedule"]["communication_rounds"],
            "step_count": 1,
            "base_period_ms": resource["schedule"]["base_period_ms"],
            "neighbor_histogram": {"0": 1},
        },
        "boot_contract": {
            "cycle_hz": 32_768,
            "profile_hz": 64_000_000,
            "activation_workspace_bytes": estimates[
                "activation_workspace_bytes_estimate"
            ],
            "kernel_scratch_bytes": estimates["cmsis_accumulator_scratch_bytes"],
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
    runtime_path = tmp_path / "runtime-report.json"
    runtime_path.write_text(
        json.dumps(
            {
                "schema": "autorole.deployable-runtime-series",
                "schema_version": 1,
                "paper_eligible": True,
                "measurements": [runtime],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    runtimes, runtime_provenance = load_deployable_runtime_report(runtime_path)
    runtime = runtimes[resource["artifact_identity_sha256"]]
    summary = summarize_candidate(
        candidate,
        [quality_run(candidate, tmp_path / "quality")],
        resource,
        resource_provenance,
        runtime_measurement=runtime,
        runtime_report=runtime_provenance,
    )

    assert summary["measured_latency_us_p95"] == 100.0
    assert summary["peak_sram_bytes"] is None
    assert summary["linked_static_sram_reserved_bytes"] == summary["static_ram_bytes"]
    assert summary["estimated_activation_arena_bytes"] == estimates[
        "activation_workspace_bytes_estimate"
    ]
    assert pareto_names([summary], include_measured_latency=True) == ["small"]

    scalar_tamper = deepcopy(summary)
    scalar_tamper["measured_latency_us_p95"] = 0.001
    with pytest.raises(ValueError, match="latency scalar disagrees"):
        pareto_names([scalar_tamper], include_measured_latency=True)

    changed = deepcopy(summary)
    changed["candidate"] = "different_workload"
    changed["measured_runtime"] = deepcopy(summary["measured_runtime"])
    changed["measured_runtime"]["workload"]["topology"] = "ring"
    with pytest.raises(ValueError, match="differs from its loaded report"):
        pareto_names([summary, changed], include_measured_latency=True)


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("mean_qat_val_auprc", 0.999, "quality scalar disagrees"),
        (
            "shape",
            {
                "hidden_dim": 9,
                "sensor_embed_dim": 8,
                "msg_embed_dim": 8,
                "message_dim": 8,
                "state_depth": 2,
            },
            "shape disagrees",
        ),
    ],
)
def test_deployable_pareto_revalidates_quality_and_shape(
    tmp_path: Path, field: str, replacement: object, message: str
) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, resource, resource_path = resource_fixture(tmp_path, candidate)
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(
        candidate,
        [quality_run(candidate, tmp_path / "quality")],
        resource,
        provenance,
    )
    changed = deepcopy(summary)
    changed[field] = replacement
    with pytest.raises(ValueError, match=message):
        pareto_names([changed])


def test_deployable_pareto_rejects_changed_quality_evaluation(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, resource, resource_path = resource_fixture(tmp_path, candidate)
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(
        candidate,
        [quality_run(candidate, tmp_path / "quality")],
        resource,
        provenance,
    )
    evaluation = summary["quality_axis_evidence"][0]["training_provenance"][
        "evaluation"
    ]
    Path(evaluation["path"]).write_text('{"val":{"auprc":0.999}}\n')
    with pytest.raises(ValueError, match="size changed|SHA-256 changed"):
        pareto_names([summary])


def test_deployable_pareto_rejects_changed_quality_contract(tmp_path: Path) -> None:
    candidate = DeployableCandidate("small", 8, 8, 8)
    _, resource, resource_path = resource_fixture(tmp_path, candidate)
    _, provenance = load_resource_report(resource_path)
    summary = summarize_candidate(
        candidate,
        [quality_run(candidate, tmp_path / "quality")],
        resource,
        provenance,
    )
    changed = deepcopy(summary)
    changed["quality_deployment_contract"] = deepcopy(
        summary["quality_deployment_contract"]
    )
    changed["quality_deployment_contract"]["model_io_contract"][
        "hidden_state_dim"
    ] = 9
    with pytest.raises(ValueError, match="model_io_contract mismatch"):
        pareto_names([changed])


def test_two_calibrated_candidates_enter_measured_energy_pareto(
    tmp_path: Path,
) -> None:
    conversion = tmp_path / "known-load.json"
    conversion.write_text('{"status":"passed"}\n', encoding="utf-8")
    conversion_evidence = file_evidence(
        conversion,
        purpose="ppk2_known_load_conversion_validation",
        reproducible=False,
    )
    summaries = []
    for name, hidden_dim, energy_uj in (("lower", 8, 4.0), ("higher", 9, 8.0)):
        candidate = DeployableCandidate(name, hidden_dim, 8, 8)
        root = tmp_path / name
        _, resource, resource_path = resource_fixture(root, candidate)
        _, resource_provenance = load_resource_report(resource_path)
        measurement, energy_provenance = paper_energy_fixture(
            root / "energy.json", resource, conversion_evidence, energy_uj
        )
        summaries.append(
            summarize_candidate(
                candidate,
                [quality_run(candidate, root / "quality")],
                resource,
                resource_provenance,
                measurement,
                energy_provenance,
            )
        )

    assert pareto_names(summaries, include_measured_energy=True) == ["lower"]
