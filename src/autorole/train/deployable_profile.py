"""Comparable quality/resource summaries for export-compatible AutoRole cells."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
from typing import Iterable, Mapping

from autorole.train.deployable_resources import (
    load_resource_report,
    quality_deployment_contract,
    resource_rows,
    validate_quality_contracts,
    validate_resource_join,
)
from autorole.train.deployable_energy import validate_deployable_energy_join


@dataclass(frozen=True)
class DeployableCandidate:
    name: str
    hidden_dim: int
    sensor_embed_dim: int
    msg_embed_dim: int
    message_dim: int = 8
    state_depth: int = 2

    def __post_init__(self) -> None:
        dimensions = (
            self.hidden_dim,
            self.sensor_embed_dim,
            self.msg_embed_dim,
            self.message_dim,
        )
        if not self.name or min(dimensions) <= 0:
            raise ValueError("candidate name and dimensions must be non-empty and positive")
        if self.state_depth not in {2, 3, 4}:
            raise ValueError("state_depth must be 2, 3, or 4")

    @property
    def shape(self) -> dict[str, int]:
        return {
            "hidden_dim": self.hidden_dim,
            "sensor_embed_dim": self.sensor_embed_dim,
            "msg_embed_dim": self.msg_embed_dim,
            "message_dim": self.message_dim,
            "state_depth": self.state_depth,
        }

    def apply(self, cfg: dict) -> dict:
        from copy import deepcopy

        output = deepcopy(cfg)
        output.setdefault("model", {}).update(self.shape)
        return output

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_DEPLOYABLE_CANDIDATES = (
    DeployableCandidate("baseline_d2", 16, 16, 16),
    DeployableCandidate("wide_d2", 112, 96, 32),
    DeployableCandidate("deep_d3", 104, 16, 16, state_depth=3),
    DeployableCandidate("deep_narrow_d4", 80, 64, 16, state_depth=4),
)


def parse_candidate(text: str) -> DeployableCandidate:
    """Parse ``name:h=16,se=16,me=16,m=8,d=2``."""

    name, separator, dimensions = text.partition(":")
    if not separator:
        raise ValueError("candidate needs name:h=...,se=...,me=...,m=...,d=...")
    aliases = {
        "h": "hidden_dim",
        "se": "sensor_embed_dim",
        "me": "msg_embed_dim",
        "m": "message_dim",
        "d": "state_depth",
    }
    values: dict[str, int] = {}
    for item in dimensions.split(","):
        key, equals, value = item.partition("=")
        if not equals or key not in aliases:
            raise ValueError(f"invalid candidate dimension {item!r}")
        values[aliases[key]] = int(value)
    required = {"hidden_dim", "sensor_embed_dim", "msg_embed_dim"}
    if not required.issubset(values):
        raise ValueError("candidate requires h, se, and me")
    values.setdefault("message_dim", 8)
    values.setdefault("state_depth", 2)
    return DeployableCandidate(name=name, **values)


def summarize_candidate(
    candidate: DeployableCandidate,
    runs: Iterable[Mapping[str, object]],
    resource: Mapping[str, object] | None = None,
    resource_report: Mapping[str, object] | None = None,
    energy_measurement: Mapping[str, object] | None = None,
    energy_report: Mapping[str, object] | None = None,
) -> dict[str, object]:
    runs = list(runs)
    if not runs:
        raise ValueError(f"candidate {candidate.name} has no completed runs")
    fields = (
        "autorole_val_auprc",
        "qat_val_auprc",
        "qat_val_calibrated_f1",
        "qat_test_auprc",
        "qat_test_calibrated_f1",
    )
    summary: dict[str, object] = {
        "candidate": candidate.name,
        "shape": candidate.shape,
        "seeds": [int(run["seed"]) for run in runs],
        "run_count": len(runs),
    }
    for field in fields:
        values = [float(run[field]) for run in runs]
        summary[f"mean_{field}"] = statistics.fmean(values)
        summary[f"std_{field}"] = statistics.pstdev(values)
    summary["mean_qat_val_auprc_delta"] = float(
        summary["mean_qat_val_auprc"] - summary["mean_autorole_val_auprc"]
    )

    quality_contracts = [run.get("deployment_contract") for run in runs]
    quality_contract = None
    if any(contract is not None for contract in quality_contracts):
        quality_contract = validate_quality_contracts(quality_contracts)
        summary["quality_deployment_contract"] = dict(quality_contract)
        summary["quality_source_config_sha256s"] = [
            contract["source_config_sha256"] for contract in quality_contracts
        ]

    if resource is not None:
        if quality_contract is None:
            raise ValueError("resource join requires the QAT deployment contract")
        resource_contract = validate_resource_join(
            quality_contract, resource, resource_report
        )
        resources = resource["resources"]
        estimates = resource["estimates"]
        summary["parameters"] = int(resource["parameters"])
        summary["flash_bytes"] = int(resources["flash"]["used_bytes"])
        summary["static_ram_bytes"] = int(resources["ram"]["static_used_bytes"])
        summary["estimated_macs_per_decision"] = int(estimates["macs_per_decision"])
        summary["estimated_inference_scratch_bytes"] = int(
            estimates["inference_scratch_bytes_estimate"]
        )
        summary["resource_claim_scope"] = (
            "linked_build_and_static_estimate_not_board_latency"
        )
        summary["resource_deployment_contract"] = resource_contract
        summary["resource_artifact_identity_sha256"] = resource[
            "artifact_identity_sha256"
        ]
        summary["resource_weight_source"] = dict(resource["weight_source"])
        summary["resource_artifacts"] = {
            name: dict(resource["artifact_files"][name])
            for name in ("weights_header", "firmware_image", "diagnostic_elf")
        }
        summary["resource_report"] = dict(resource_report)
    if energy_measurement is not None:
        if resource is None:
            raise ValueError("measured energy requires an exact resource artifact")
        measured = validate_deployable_energy_join(
            resource, energy_measurement, energy_report
        )
        summary["measured_energy"] = measured
        summary["mean_measured_decision_energy_uj"] = float(
            measured["metrics"]["mean_decision_energy_uj"]
        )
        summary["energy_report"] = dict(energy_report)
    return summary


def pareto_names(
    rows: Iterable[Mapping[str, object]], *, include_measured_energy: bool = False
) -> list[str]:
    """Return validation-quality/resource non-dominated candidates.

    Validation AUPRC is maximized; linked Flash, MACs, and estimated inference
    scratch are minimized. Test metrics are intentionally excluded from selection.
    """

    rows = list(rows)
    required = (
        "mean_qat_val_auprc",
        "flash_bytes",
        "static_ram_bytes",
        "estimated_macs_per_decision",
        "estimated_inference_scratch_bytes",
    )
    if any(any(field not in row for field in required) for row in rows):
        return []
    energy_field = "mean_measured_decision_energy_uj"
    if include_measured_energy and any(energy_field not in row for row in rows):
        raise ValueError(
            "measured-energy Pareto requires a valid measurement for every candidate"
        )

    def dominates(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
        better_or_equal = (
            float(left["mean_qat_val_auprc"]) >= float(right["mean_qat_val_auprc"])
            and int(left["flash_bytes"]) <= int(right["flash_bytes"])
            and int(left["static_ram_bytes"]) <= int(right["static_ram_bytes"])
            and int(left["estimated_macs_per_decision"])
            <= int(right["estimated_macs_per_decision"])
            and int(left["estimated_inference_scratch_bytes"])
            <= int(right["estimated_inference_scratch_bytes"])
            and (
                not include_measured_energy
                or float(left[energy_field]) <= float(right[energy_field])
            )
        )
        strictly_better = (
            float(left["mean_qat_val_auprc"]) > float(right["mean_qat_val_auprc"])
            or int(left["flash_bytes"]) < int(right["flash_bytes"])
            or int(left["static_ram_bytes"]) < int(right["static_ram_bytes"])
            or int(left["estimated_macs_per_decision"])
            < int(right["estimated_macs_per_decision"])
            or int(left["estimated_inference_scratch_bytes"])
            < int(right["estimated_inference_scratch_bytes"])
            or (
                include_measured_energy
                and float(left[energy_field]) < float(right[energy_field])
            )
        )
        return better_or_equal and strictly_better

    return [
        str(row["candidate"])
        for row in rows
        if not any(dominates(other, row) for other in rows if other is not row)
    ]


__all__ = [
    "DEFAULT_DEPLOYABLE_CANDIDATES",
    "DeployableCandidate",
    "load_resource_report",
    "pareto_names",
    "parse_candidate",
    "quality_deployment_contract",
    "resource_rows",
    "summarize_candidate",
]
