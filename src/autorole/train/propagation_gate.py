"""Frozen validation-only entry gate for joint synthetic graph propagation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.neighbor_regression import audit_causal_neighbor_regression
from autorole.data.types import load_sensor_graph, save_sensor_graph
from autorole.data.virtual_views import CausalVirtualViewConfig, virtualize_sensor_node
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.checkpoints import processed_fingerprint
from autorole.utils.provenance import file_evidence


SCHEMA = "autorole.propagation-entry-gate"
CLAIM_SCOPE = "joint_synthetic_propagation_and_communication_not_physical_geometry"


def load_propagation_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    payload = source.read_bytes()
    contract = yaml.safe_load(payload) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("propagation gate contract must be a mapping")
    if contract.get("schema") != SCHEMA or contract.get("schema_version") != 1:
        raise ValueError("unsupported propagation gate contract schema")
    if contract.get("status") != "frozen_exploratory":
        raise ValueError("propagation gate contract must be frozen before execution")
    if contract.get("claim_scope") != CLAIM_SCOPE:
        raise ValueError("propagation gate must retain its synthetic-topology claim scope")
    source_contract = contract.get("source")
    views = contract.get("virtual_views")
    gate = contract.get("gate")
    outputs = contract.get("outputs")
    if not all(isinstance(item, Mapping) for item in (source_contract, views, gate, outputs)):
        raise ValueError("propagation gate contract has incomplete sections")
    if source_contract.get("held_out_test_consulted") is not False:
        raise ValueError("propagation entry gate must keep test held out")
    if gate.get("fit_split") != "train" or gate.get("evaluation_split") != "val":
        raise ValueError("propagation entry gate must fit on train and evaluate on validation")
    if gate.get("pass_rule") != "every_declared_channel_passes":
        raise ValueError("propagation entry gate has an unsupported pass rule")
    if gate.get("baseline") != "previous_local_value" or gate.get("candidate") != (
        "previous_local_value_plus_previous_incoming_neighbor_mean"
    ):
        raise ValueError("propagation entry gate has an unsupported comparison")
    if gate.get("on_pass") != "allow_one_bounded_indoor_fire_ctde_seed" or gate.get(
        "on_failure"
    ) != "stop_without_threshold_or_topology_tuning":
        raise ValueError("propagation entry gate has an unsupported stop rule")
    channels = source_contract.get("channels")
    if (
        not isinstance(channels, list)
        or not channels
        or any(not isinstance(value, int) or isinstance(value, bool) for value in channels)
        or len(set(channels)) != len(channels)
    ):
        raise ValueError("propagation entry gate channels must be unique integers")
    config = CausalVirtualViewConfig(**dict(views))
    config.validate()
    for field in ("min_train_samples", "min_val_samples"):
        if not isinstance(gate.get(field), int) or isinstance(gate.get(field), bool):
            raise ValueError(f"propagation gate {field} must be an integer")
    if int(gate["min_train_samples"]) <= 2 or int(gate["min_val_samples"]) <= 0:
        raise ValueError("propagation gate sample thresholds are invalid")
    if not 0.0 <= float(gate.get("min_rmse_reduction", -1.0)) < 1.0:
        raise ValueError("propagation gate RMSE threshold is invalid")
    if not 0.0 < float(gate.get("min_improved_node_fraction", 0.0)) <= 1.0:
        raise ValueError("propagation gate improved-node threshold is invalid")
    provenance = {
        **file_evidence(source, purpose="frozen_propagation_gate_contract"),
        "contract_sha256": canonical_sha256(contract),
    }
    return dict(contract), provenance


def propagation_gate_plan(contract: Mapping[str, object], provenance: Mapping[str, object]) -> dict:
    source = contract["source"]
    outputs = contract["outputs"]
    processed = Path(str(source["processed"]))
    actual_fingerprint = processed_fingerprint(processed)
    if actual_fingerprint != source.get("fingerprint"):
        raise ValueError("propagation source fingerprint changed")
    data = load_sensor_graph(processed, normalize=False)
    source_node = int(source["source_node"])
    channels = [int(value) for value in source["channels"]]
    if not 0 <= source_node < data.x.shape[1]:
        raise ValueError("propagation source node is out of range")
    if min(channels) < 0 or max(channels) >= data.x.shape[2]:
        raise ValueError("propagation gate channel is out of range")
    output_processed = Path(str(outputs["processed"]))
    output_report = Path(str(outputs["report"]))
    if "_exploratory" not in output_processed.parts or "_exploratory" not in output_report.parts:
        raise ValueError("propagation entry artifacts must stay under _exploratory")
    config = CausalVirtualViewConfig(**dict(contract["virtual_views"]))
    dense_bytes = int(data.x.shape[0]) * config.num_nodes * int(data.x.shape[2]) * 8
    return {
        "schema": "autorole.propagation-entry-gate-plan.v1",
        "claim_scope": contract["claim_scope"],
        "contract": dict(provenance),
        "source": {
            "processed": str(processed),
            "fingerprint": actual_fingerprint,
            "shape": list(data.x.shape),
            "source_node": source_node,
            "channels": channels,
        },
        "virtual_views": asdict(config),
        "estimated_dense_x_mask_bytes": dense_bytes,
        "outputs": {
            "processed": str(output_processed),
            "report": str(output_report),
        },
        "held_out_test_consulted": False,
    }


def execute_propagation_gate(
    contract: Mapping[str, object], provenance: Mapping[str, object]
) -> dict:
    plan = propagation_gate_plan(contract, provenance)
    output_processed = Path(plan["outputs"]["processed"])
    output_report = Path(plan["outputs"]["report"])
    if output_processed.exists() or output_report.exists():
        raise ValueError("propagation gate refuses to overwrite an existing artifact")
    source = load_sensor_graph(plan["source"]["processed"], normalize=False)
    virtual = virtualize_sensor_node(
        source,
        int(plan["source"]["source_node"]),
        CausalVirtualViewConfig(**dict(plan["virtual_views"])),
        source_fingerprint=str(plan["source"]["fingerprint"]),
    )
    gate = contract["gate"]
    reports = []
    for channel in plan["source"]["channels"]:
        reports.append(
            audit_causal_neighbor_regression(
                virtual,
                channel=int(channel),
                min_train_samples=int(gate["min_train_samples"]),
                min_val_samples=int(gate["min_val_samples"]),
                min_incremental_rmse_reduction=float(gate["min_rmse_reduction"]),
                min_improved_node_fraction=float(gate["min_improved_node_fraction"]),
            )
        )
    passed = all(
        report["decision"]["passes_incremental_neighbor_gate"] for report in reports
    )
    save_sensor_graph(virtual, output_processed)
    result = {
        **plan,
        "schema": "autorole.propagation-entry-gate-result.v1",
        "output_fingerprint": processed_fingerprint(output_processed),
        "channel_reports": reports,
        "decision": {
            "passed": passed,
            "action": gate["on_pass"] if passed else gate["on_failure"],
        },
    }
    result["result_sha256"] = canonical_sha256(result)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    temporary = output_report.with_suffix(output_report.suffix + ".tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(output_report)
    return result


__all__ = [
    "execute_propagation_gate",
    "load_propagation_contract",
    "propagation_gate_plan",
]
