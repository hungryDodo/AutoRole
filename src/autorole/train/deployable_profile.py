"""Comparable quality/resource summaries for export-compatible AutoRole cells."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
from typing import Iterable, Mapping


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


def _shape_key(shape: Mapping[str, int]) -> tuple[int, int, int, int, int]:
    return (
        int(shape["hidden_dim"]),
        int(shape["sensor_embed_dim"]),
        int(shape["msg_embed_dim"]),
        int(shape["message_dim"]),
        int(shape.get("state_depth", 2)),
    )


def resource_rows(report: Mapping[str, object]) -> dict[tuple[int, ...], dict]:
    """Index successful capacity-build rows by exact model shape."""

    output = {}
    for row in report.get("candidates", []):
        if row.get("build_passed") and isinstance(row.get("shape"), Mapping):
            output[_shape_key(row["shape"])] = row
    return output


def summarize_candidate(
    candidate: DeployableCandidate,
    runs: Iterable[Mapping[str, object]],
    resource: Mapping[str, object] | None = None,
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
    if resource is not None:
        resources = resource["resources"]
        estimates = resource["estimates"]
        summary["parameters"] = int(resource["parameters"])
        summary["flash_bytes"] = int(resources["flash"]["used_bytes"])
        summary["static_ram_bytes"] = int(resources["ram"]["static_used_bytes"])
        summary["estimated_macs_per_decision"] = int(estimates["macs_per_decision"])
        summary["estimated_inference_scratch_bytes"] = int(
            estimates["inference_scratch_bytes_estimate"]
        )
        summary["resource_claim_scope"] = "linked_build_and_static_estimate_not_board_latency"
    return summary


def pareto_names(rows: Iterable[Mapping[str, object]]) -> list[str]:
    """Return validation-quality/resource non-dominated candidates.

    Validation AUPRC is maximized; linked Flash, MACs, and estimated inference
    scratch are minimized. Test metrics are intentionally excluded from selection.
    """

    rows = list(rows)
    required = (
        "mean_qat_val_auprc",
        "flash_bytes",
        "estimated_macs_per_decision",
        "estimated_inference_scratch_bytes",
    )
    if any(any(field not in row for field in required) for row in rows):
        return []

    def dominates(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
        better_or_equal = (
            float(left["mean_qat_val_auprc"]) >= float(right["mean_qat_val_auprc"])
            and int(left["flash_bytes"]) <= int(right["flash_bytes"])
            and int(left["estimated_macs_per_decision"])
            <= int(right["estimated_macs_per_decision"])
            and int(left["estimated_inference_scratch_bytes"])
            <= int(right["estimated_inference_scratch_bytes"])
        )
        strictly_better = (
            float(left["mean_qat_val_auprc"]) > float(right["mean_qat_val_auprc"])
            or int(left["flash_bytes"]) < int(right["flash_bytes"])
            or int(left["estimated_macs_per_decision"])
            < int(right["estimated_macs_per_decision"])
            or int(left["estimated_inference_scratch_bytes"])
            < int(right["estimated_inference_scratch_bytes"])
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
    "pareto_names",
    "parse_candidate",
    "resource_rows",
    "summarize_candidate",
]
