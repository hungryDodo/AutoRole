"""Comparable quality/resource summaries for export-compatible AutoRole cells."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import statistics
from typing import Iterable, Mapping

from autorole.train.deployable_contracts import _require_sha256
from autorole.train.deployable_resources import (
    load_resource_report,
    quality_deployment_contract,
    resource_rows,
    validate_quality_contracts,
    validate_resource_join,
    validate_structural_resource_join,
)
from autorole.train.deployable_energy import (
    load_deployable_energy_report,
    validate_deployable_energy_join,
)
from autorole.train.deployable_runtime import (
    load_deployable_runtime_report,
    validate_deployable_runtime_join,
)
from autorole.train.deployable_quality import (
    quality_axis_evidence,
    validate_quality_axis,
)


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


def _quality_checkpoint_sha256s(
    axis_evidence: object,
) -> list[str]:
    if not isinstance(axis_evidence, list) or not axis_evidence:
        raise ValueError("quality evidence must include checkpoint evidence")
    checkpoint_sha256s: list[str] = []
    for record in axis_evidence:
        provenance = (
            record.get("training_provenance")
            if isinstance(record, Mapping)
            else None
        )
        checkpoint = (
            provenance.get("checkpoint") if isinstance(provenance, Mapping) else None
        )
        if not isinstance(checkpoint, Mapping):
            raise ValueError("quality evidence is missing its checkpoint evidence")
        checkpoint_sha256s.append(
            _require_sha256(checkpoint.get("sha256"), "quality checkpoint")
        )
    return checkpoint_sha256s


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
    runtime_measurement: Mapping[str, object] | None = None,
    runtime_report: Mapping[str, object] | None = None,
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
    axis_evidence = quality_axis_evidence(runs)
    if axis_evidence is not None:
        summary["quality_axis_evidence"] = axis_evidence

    if resource is not None:
        if quality_contract is None:
            raise ValueError("resource join requires the QAT deployment contract")
        if axis_evidence is None:
            resource_contract = validate_structural_resource_join(
                quality_contract, resource, resource_report
            )
            resource_claim_scope = "unbound_structural_only"
        else:
            quality_checkpoint_sha256s = _quality_checkpoint_sha256s(axis_evidence)
            resource_contract = validate_resource_join(
                quality_contract,
                resource,
                resource_report,
                quality_checkpoint_sha256s=quality_checkpoint_sha256s,
            )
            resource_claim_scope = (
                "linked_build_and_static_estimate_not_board_latency"
            )
        resources = resource["resources"]
        estimates = resource["estimates"]
        summary["parameters"] = int(resource["parameters"])
        summary["flash_bytes"] = int(resources["flash"]["used_bytes"])
        summary["static_ram_bytes"] = int(resources["ram"]["static_used_bytes"])
        summary["linked_static_sram_reserved_bytes"] = summary["static_ram_bytes"]
        summary["estimated_macs_per_decision"] = int(estimates["macs_per_decision"])
        summary["estimated_inference_scratch_bytes"] = int(
            estimates["inference_scratch_bytes_estimate"]
        )
        summary["estimated_activation_peak_live_bytes"] = int(
            estimates["activation_peak_live_bytes"]
        )
        summary["estimated_activation_arena_bytes"] = int(
            estimates["activation_workspace_bytes_estimate"]
        )
        summary["estimated_kernel_scratch_bytes"] = int(
            estimates["cmsis_accumulator_scratch_bytes"]
        )
        summary["peak_sram_bytes"] = None
        summary["peak_sram_evidence"] = (
            "incomplete_do_not_sum_linked_reservations_planner_arena_and_stack_highwater"
        )
        summary["resource_claim_scope"] = resource_claim_scope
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
        if measured.get("paper_eligible") is True:
            summary["measured_energy"] = measured
            summary["mean_measured_decision_energy_uj"] = float(
                measured["metrics"]["mean_decision_energy_uj"]
            )
        else:
            summary["provisional_energy_diagnostic"] = measured
            summary["mean_provisional_energy_diagnostic_uj"] = float(
                measured["metrics"]["mean_decision_energy_uj"]
            )
        summary["energy_report"] = dict(energy_report)
    if runtime_measurement is not None:
        if resource is None:
            raise ValueError("board runtime requires an exact resource artifact")
        runtime = validate_deployable_runtime_join(
            resource, runtime_measurement, runtime_report
        )
        if runtime.get("paper_eligible") is True:
            summary["measured_runtime"] = runtime
            summary["measured_latency_us_p50"] = float(
                runtime["metrics"]["latency_us_p50"]
            )
            summary["measured_latency_us_p95"] = float(
                runtime["metrics"]["latency_us_p95"]
            )
            summary["measured_stack_highwater_by_thread_bytes"] = dict(
                runtime["metrics"]["stack_highwater_by_thread_bytes"]
            )
            summary["minimum_stack_free_by_thread_bytes"] = dict(
                runtime["metrics"]["minimum_stack_free_by_thread_bytes"]
            )
        else:
            summary["provisional_runtime_diagnostic"] = runtime
        summary["runtime_report"] = dict(runtime_report)
    summary["pareto_axis_evidence"] = {
        "quality": "validation",
        "flash_bytes": "linked",
        "static_ram_bytes": "linked_reserved",
        "macs_per_decision": "estimated",
        "inference_scratch_bytes": "estimated_planner",
        "decision_energy": (
            "board_measured_calibrated"
            if "mean_measured_decision_energy_uj" in summary
            else "absent_or_provisional_diagnostic"
        ),
        "latency": (
            "board_measured_artifact_bound"
            if "measured_latency_us_p95" in summary
            else "absent_or_provisional_diagnostic"
        ),
    }
    return summary


def pareto_names(
    rows: Iterable[Mapping[str, object]],
    *,
    include_measured_energy: bool = False,
    include_measured_latency: bool = False,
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
    evidence_markers = {
        "resource_report",
        "resource_artifact_identity_sha256",
        "resource_deployment_contract",
        "resource_artifacts",
        "quality_axis_evidence",
        "quality_deployment_contract",
        "measured_energy",
        "energy_report",
        "measured_runtime",
        "runtime_report",
    }
    evidence_bearing = [
        any(field in row for field in evidence_markers) for row in rows
    ]
    if any(evidence_bearing) and not all(
        isinstance(row.get("resource_report"), Mapping) for row in rows
    ):
        raise ValueError(
            "evidence-bearing Pareto rows require complete resource report provenance"
        )
    energy_field = "mean_measured_decision_energy_uj"
    if include_measured_energy and any(energy_field not in row for row in rows):
        raise ValueError(
            "measured-energy Pareto requires a valid measurement for every candidate"
        )
    quality_values: dict[int, float] = {}
    quality_comparison_contracts: dict[int, object] = {}

    def verified_resource(row: Mapping[str, object]) -> dict:
        report = row.get("resource_report")
        if not isinstance(report, Mapping) or not report.get("path"):
            raise ValueError("measured Pareto requires resource report provenance")
        resources, provenance = load_resource_report(report["path"])
        if provenance.get("sha256") != report.get("sha256"):
            raise ValueError("resource report provenance changed before Pareto selection")
        artifact_sha = row.get("resource_artifact_identity_sha256")
        resource = next(
            (
                candidate
                for candidate in resources.values()
                if candidate.get("artifact_identity_sha256") == artifact_sha
            ),
            None,
        )
        if resource is None:
            raise ValueError("Pareto candidate is absent from its resource report")
        if row.get("shape") != resource.get("shape"):
            raise ValueError("Pareto candidate shape disagrees with its resource report")
        quality_contract = row.get("quality_deployment_contract")
        if not isinstance(quality_contract, Mapping):
            raise ValueError("deployable Pareto requires its quality deployment contract")
        if row.get("quality_axis_evidence") is None:
            quality = validate_quality_axis(row, require_file_evidence=True)
        else:
            validate_resource_join(
                quality_contract,
                resource,
                provenance,
                quality_checkpoint_sha256s=_quality_checkpoint_sha256s(
                    row.get("quality_axis_evidence")
                ),
            )
            quality = validate_quality_axis(row, require_file_evidence=True)
        quality_values[id(row)] = float(quality["mean_qat_val_auprc"])
        quality_comparison_contracts[id(row)] = quality["comparison_contract"]
        expected = {
            "flash_bytes": resource["resources"]["flash"]["used_bytes"],
            "static_ram_bytes": resource["resources"]["ram"]["static_used_bytes"],
            "estimated_macs_per_decision": resource["estimates"]["macs_per_decision"],
            "estimated_inference_scratch_bytes": resource["estimates"][
                "inference_scratch_bytes_estimate"
            ],
        }
        if any(row.get(name) != value for name, value in expected.items()):
            raise ValueError("Pareto resource scalar disagrees with its resource report")
        return resource

    has_resource_provenance = [
        isinstance(row.get("resource_report"), Mapping) for row in rows
    ]
    if any(has_resource_provenance):
        if not all(has_resource_provenance):
            raise ValueError("Pareto rows cannot mix deployable and unbound resources")
        for row in rows:
            verified_resource(row)
        if len(
            {
                json.dumps(
                    quality_comparison_contracts[id(row)],
                    sort_keys=True,
                    separators=(",", ":"),
                )
                for row in rows
            }
        ) != 1:
            raise ValueError(
                "deployable Pareto requires identical validation comparison contracts"
            )

    energy_values: dict[int, float] = {}
    if include_measured_energy:
        for row in rows:
            resource = verified_resource(row)
            report = row.get("energy_report")
            if not isinstance(report, Mapping) or report.get("paper_eligible") is not True:
                raise ValueError(
                    "measured-energy Pareto requires complete paper-eligible evidence objects"
                )
            measurements, provenance = load_deployable_energy_report(report["path"])
            if provenance.get("sha256") != report.get("sha256"):
                raise ValueError("energy report provenance changed before Pareto selection")
            artifact_sha = resource["artifact_identity_sha256"]
            measurement = measurements.get(artifact_sha)
            if measurement is None or measurement != row.get("measured_energy"):
                raise ValueError("Pareto energy evidence differs from its loaded report")
            joined = validate_deployable_energy_join(resource, measurement, provenance)
            value = float(joined["metrics"]["mean_decision_energy_uj"])
            if value != float(row[energy_field]):
                raise ValueError("Pareto energy scalar disagrees with measured evidence")
            energy_values[id(row)] = value
    if include_measured_energy:
        energy_contracts = {
            json.dumps(
                {
                    "board": row["measured_energy"]["board"],
                    "ppk2": {
                        "serial": row["measured_energy"]["ppk2"]["serial"],
                        "calibrated": row["measured_energy"]["ppk2"]["calibrated"],
                        "conversion_method": row["measured_energy"]["ppk2"][
                            "conversion_validation"
                        ]["method"],
                        "conversion_evidence_sha256": row["measured_energy"]["ppk2"][
                            "conversion_validation"
                        ]["evidence"]["sha256"],
                    },
                    "measurement_contract": row["measured_energy"][
                        "measurement_contract"
                    ],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in rows
        }
        if len(energy_contracts) != 1:
            raise ValueError(
                "measured-energy Pareto requires identical board and measurement contracts"
            )
    latency_field = "measured_latency_us_p95"
    if include_measured_latency and any(latency_field not in row for row in rows):
        raise ValueError(
            "measured-latency Pareto requires a valid runtime for every candidate"
        )
    latency_values: dict[int, float] = {}
    if include_measured_latency:
        for row in rows:
            resource = verified_resource(row)
            report = row.get("runtime_report")
            if not isinstance(report, Mapping) or report.get("paper_eligible") is not True:
                raise ValueError(
                    "measured-latency Pareto requires complete paper-eligible evidence objects"
                )
            measurements, provenance = load_deployable_runtime_report(report["path"])
            if provenance.get("sha256") != report.get("sha256"):
                raise ValueError("runtime report provenance changed before Pareto selection")
            artifact_sha = resource["artifact_identity_sha256"]
            measurement = measurements.get(artifact_sha)
            if measurement is None or measurement != row.get("measured_runtime"):
                raise ValueError("Pareto runtime evidence differs from its loaded report")
            joined = validate_deployable_runtime_join(resource, measurement, provenance)
            value = float(joined["metrics"]["latency_us_p95"])
            if value != float(row[latency_field]):
                raise ValueError("Pareto latency scalar disagrees with measured evidence")
            latency_values[id(row)] = value
    if include_measured_latency:
        runtime_contracts = {
            json.dumps(
                {
                    "board": row["measured_runtime"]["board"],
                    "workload": row["measured_runtime"]["workload"],
                    "cycle_hz": row["measured_runtime"]["boot_contract"]["cycle_hz"],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in rows
        }
        if len(runtime_contracts) != 1:
            raise ValueError(
                "measured-latency Pareto requires identical board, workload, and clock"
            )

    def dominates(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
        better_or_equal = (
            quality_values.get(id(left), float(left["mean_qat_val_auprc"]))
            >= quality_values.get(id(right), float(right["mean_qat_val_auprc"]))
            and int(left["flash_bytes"]) <= int(right["flash_bytes"])
            and int(left["static_ram_bytes"]) <= int(right["static_ram_bytes"])
            and int(left["estimated_macs_per_decision"])
            <= int(right["estimated_macs_per_decision"])
            and int(left["estimated_inference_scratch_bytes"])
            <= int(right["estimated_inference_scratch_bytes"])
            and (
                not include_measured_energy
                or energy_values[id(left)] <= energy_values[id(right)]
            )
            and (
                not include_measured_latency
                or latency_values[id(left)] <= latency_values[id(right)]
            )
        )
        strictly_better = (
            quality_values.get(id(left), float(left["mean_qat_val_auprc"]))
            > quality_values.get(id(right), float(right["mean_qat_val_auprc"]))
            or int(left["flash_bytes"]) < int(right["flash_bytes"])
            or int(left["static_ram_bytes"]) < int(right["static_ram_bytes"])
            or int(left["estimated_macs_per_decision"])
            < int(right["estimated_macs_per_decision"])
            or int(left["estimated_inference_scratch_bytes"])
            < int(right["estimated_inference_scratch_bytes"])
            or (
                include_measured_energy
                and energy_values[id(left)] < energy_values[id(right)]
            )
            or (
                include_measured_latency
                and latency_values[id(left)] < latency_values[id(right)]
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
