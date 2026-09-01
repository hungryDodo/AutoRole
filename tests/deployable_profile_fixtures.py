"""Shared file-bound fixtures for deployable profile tests."""

from __future__ import annotations

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
import yaml

from autorole.train.deployable_energy import load_deployable_energy_report
from autorole.train.deployable_profile import (
    DeployableCandidate,
    quality_deployment_contract,
)
from autorole.utils.config import load_config
from autorole.train.checkpoints import config_fingerprint
from autorole.train.evaluation import EVALUATION_PROTOCOL
from autorole.utils.provenance import file_evidence


CAPACITY = runpy.run_path(
    "scripts/hardware/search_capacity.py", run_name="deployable_capacity_fixture"
)


def resource_fixture(
    tmp_path: Path,
    candidate: DeployableCandidate,
    checkpoint: Path | None = None,
):
    config = Path("configs/default.yaml")
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = tmp_path / "config.yaml"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(yaml.safe_dump(payload["cfg"]), encoding="utf-8")
    shape = CAPACITY["ModelShape"](**candidate.shape)
    report = CAPACITY["run_search"](
        SimpleNamespace(
            config=config,
            widths=(),
            shape=(shape,),
            multiaxis_trials=0,
            work_dir=tmp_path / "capacity-work",
            output=tmp_path / "capacity.json",
            timeout=1.0,
            stop_on_failure=True,
            dry_run=True,
            cmsis_nn=False,
            cmsis_output_tile=64,
            cmsis_message_batch=1,
            direct_dsp=False,
            inference_strides=(1,),
            communication_rounds=(1,),
            base_period_ms=20,
            node_id=3,
            checkpoint=checkpoint,
        )
    )
    row = report["candidates"][0]
    row["build_passed"] = True
    row["resources"] = {
        "flash": {"used_bytes": 10},
        "ram": {"static_used_bytes": 5},
    }
    row["release_budget_fit"] = True
    header = Path(row["generated_dir"]) / "weights_autorole.h"
    elf = Path(row["build_dir"]) / "zephyr" / "zephyr.elf"
    image = Path(row["build_dir"]) / "zephyr" / "zephyr.hex"
    for artifact, content in ((header, b"h"), (elf, b"e"), (image, b"i")):
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(content)
    row["artifact_files"] = {
        "schema": report["artifact_file_schema"],
        "weights_header": file_evidence(
            header, purpose="quantized_weights_c_header", reproducible=True
        ),
        "diagnostic_elf": file_evidence(
            elf, purpose="section_symbol_and_stack_diagnostics", reproducible=False
        ),
        "firmware_image": {
            **file_evidence(
                image, purpose="flashable_firmware_identity", reproducible=True
            ),
            "format": "intel_hex",
        },
    }
    path = tmp_path / "capacity.json"
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    return report, row, path


def quality_run(
    candidate: DeployableCandidate, evidence_dir: Path | None = None
) -> dict[str, object]:
    cfg = candidate.apply(load_config("configs/default.yaml"))
    run = {
        "seed": 1,
        "autorole_val_auprc": 0.8,
        "qat_val_auprc": 0.75,
        "qat_val_calibrated_f1": 0.7,
        "qat_test_auprc": 0.1,
        "qat_test_calibrated_f1": 0.2,
        "deployment_contract": quality_deployment_contract(cfg),
    }
    if evidence_dir is None:
        return run
    cfg["seed"] = int(run["seed"])
    cfg["model"]["quantization"] = {
        **cfg["model"].get("quantization", {}),
        "enabled": True,
        "mode": "qat_q7",
    }
    run["deployment_contract"] = quality_deployment_contract(cfg)
    evidence_dir.mkdir(parents=True)
    checkpoint = evidence_dir / "qat.pt"
    evaluation = evidence_dir / "evaluation.json"
    manifest = evidence_dir / "run_manifest.json"
    evaluation.write_text(
        json.dumps(
            {
                "train": {"evaluation_protocol": EVALUATION_PROTOCOL},
                "val": {
                    "auprc": run["qat_val_auprc"],
                    "evaluation_protocol": EVALUATION_PROTOCOL,
                    "selection_policy": "class_balanced_contiguous_causal_window",
                    "recurrent_state_protocol": (
                        "causal_order_reset_on_index_gap_or_sequence_reset"
                    ),
                    "steps": 16,
                },
                "test": {"evaluation_protocol": EVALUATION_PROTOCOL},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    direct = {
        "stage": "qat",
        "task": "external_event_validation",
        "data_fingerprint": "d" * 64,
        "split_id": "2" * 64,
        "chain_id": "c" * 64,
        "config_fingerprint": config_fingerprint(cfg),
    }
    torch.save({"cfg": cfg, "seed": run["seed"], **direct}, checkpoint)
    checkpoint_evidence = file_evidence(
        checkpoint, purpose="qat_checkpoint", reproducible=False
    )
    evaluation_evidence = file_evidence(
        evaluation, purpose="quality_evaluation", reproducible=False
    )
    manifest.write_text(
        json.dumps(
            {
                **direct,
                "seed": run["seed"],
                "checkpoint_sha256": checkpoint_evidence["sha256"],
                "evaluation_sha256": evaluation_evidence["sha256"],
                    "evaluation_checkpoint_sha256": checkpoint_evidence["sha256"],
                    "evaluation_protocol": EVALUATION_PROTOCOL,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    run["training_provenance"] = {
        "schema": "autorole.quality-run-provenance-v1",
        "checkpoint": checkpoint_evidence,
        "evaluation": evaluation_evidence,
        "run_manifest": file_evidence(
            manifest, purpose="training_lineage_manifest", reproducible=False
        ),
        **direct,
    }
    return run


def paper_energy_fixture(
    path: Path,
    resource: dict,
    conversion_evidence: dict,
    value_uj: float,
) -> tuple[dict, dict]:
    measurement = {
        "resource_artifact_identity_sha256": resource["artifact_identity_sha256"],
        "firmware_image_sha256": resource["artifact_files"]["firmware_image"][
            "sha256"
        ],
        "kernel": resource["deployment_contract"]["kernel"],
        "board": {
            "target": "nrf52840dk/nrf52840",
            "node_id": 3,
            "hardware_uid": "001050299869",
        },
        "ppk2": {
            "serial": "TEST-PPK2",
            "calibrated": True,
            "conversion_validation": {
                "method": "known_load",
                "evidence": conversion_evidence,
            },
        },
        "measurement_contract": {
            "id": "operator-v1",
            "marker_contract": "operator_batch_v1",
            "independent_power_cycles": 3,
            "voltage_mv": 3000,
        },
        "metrics": {
            "mean_decision_energy_uj": value_uj,
            "std_decision_energy_uj": 0.1,
            "p95_decision_energy_uj": value_uj + 0.2,
            "mean_latency_us": 100.0,
        },
        "raw_sha256": ["1" * 64, "2" * 64, "3" * 64],
    }
    path.write_text(
        json.dumps(
            {
                "schema": "autorole.deployable-energy-series",
                "schema_version": 1,
                "paper_eligible": True,
                "measurements": [measurement],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    measurements, provenance = load_deployable_energy_report(path)
    return measurements[resource["artifact_identity_sha256"]], provenance


__all__ = ["paper_energy_fixture", "quality_run", "resource_fixture"]
