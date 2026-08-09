"""Provenance-checked energy coefficients for realized continuous-role actions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import yaml

from autorole.models.role_decoder import ACTION_NAMES


EVENT_NAMES = (
    "received_message",
    "received_payload_element",
    "role_update",
    "role_switch_l1",
    "fault_recovery",
)
EVIDENCE_CLASSES = frozenset(
    {"measured", "proxy", "unmeasured_disabled", "zero_by_contract"}
)


@dataclass(frozen=True)
class EnergyCostProfile:
    path: Path
    sha256: str
    schema_version: int
    profile_id: str
    paper_eligible: bool
    weights_uj: tuple[float, ...]
    sources: tuple[str, ...]
    evidence_classes: tuple[str, ...]
    event_weights_uj: tuple[float, ...]
    event_sources: tuple[str, ...]
    event_evidence_classes: tuple[str, ...]
    normalization_reference_uj: float
    provenance: dict

    def as_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "path": str(self.path),
            "sha256": self.sha256,
            "schema_version": self.schema_version,
            "paper_eligible": self.paper_eligible,
            "action_names": list(ACTION_NAMES),
            "weights_uj": list(self.weights_uj),
            "sources": dict(zip(ACTION_NAMES, self.sources)),
            "evidence_classes": dict(zip(ACTION_NAMES, self.evidence_classes)),
            "event_names": list(EVENT_NAMES),
            "event_weights_uj": list(self.event_weights_uj),
            "event_sources": dict(zip(EVENT_NAMES, self.event_sources)),
            "event_evidence_classes": dict(
                zip(EVENT_NAMES, self.event_evidence_classes)
            ),
            "normalization_reference_uj": self.normalization_reference_uj,
            "provenance": self.provenance,
        }


def _components(
    data: dict,
    key: str,
    names: tuple[str, ...],
    *,
    require_evidence_class: bool,
) -> tuple[tuple[float, ...], tuple[str, ...], tuple[str, ...]]:
    components = data.get(key) or {}
    if set(components) != set(names):
        raise ValueError(f"{key} must contain exactly {list(names)}")
    weights = []
    sources = []
    evidence_classes = []
    for name in names:
        row = components[name]
        if not isinstance(row, dict):
            raise ValueError(f"energy component {name} must be a mapping")
        value = float(row["value"])
        provenance = str(row.get("source", "")).strip()
        evidence_class = str(row.get("evidence_class", "legacy_unspecified")).strip()
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"energy component {name} must be finite and non-negative")
        if not provenance:
            raise ValueError(f"energy component {name} is missing source provenance")
        if require_evidence_class and evidence_class not in EVIDENCE_CLASSES:
            raise ValueError(
                f"energy component {name} evidence_class must be one of "
                f"{sorted(EVIDENCE_CLASSES)}"
            )
        weights.append(value)
        sources.append(provenance)
        evidence_classes.append(evidence_class)
    return tuple(weights), tuple(sources), tuple(evidence_classes)


def load_energy_cost_profile(
    path: str | Path, *, allow_provisional: bool = False
) -> EnergyCostProfile:
    source = Path(path)
    payload_bytes = source.read_bytes()
    data = yaml.safe_load(payload_bytes) or {}
    schema_version = data.get("schema_version")
    if data.get("schema") != "autorole.energy-cost-profile" or schema_version not in {1, 2}:
        raise ValueError("unsupported energy-cost profile schema")
    paper_eligible = bool(data.get("paper_eligible", False))
    if not paper_eligible and not allow_provisional:
        raise ValueError(
            "energy-cost profile is provisional; pass allow_provisional only for exploratory runs"
        )
    weights, sources, evidence_classes = _components(
        data,
        "components_uj",
        tuple(ACTION_NAMES),
        require_evidence_class=schema_version == 2,
    )
    if not sum(weights):
        raise ValueError("energy-cost profile must contain at least one positive component")
    if schema_version == 1:
        event_weights = (0.0,) * len(EVENT_NAMES)
        event_sources = ("schema_v1_event_not_modeled",) * len(EVENT_NAMES)
        event_evidence = ("legacy_unspecified",) * len(EVENT_NAMES)
        normalization = float(sum(weights))
    else:
        event_weights, event_sources, event_evidence = _components(
            data,
            "event_components_uj",
            EVENT_NAMES,
            require_evidence_class=True,
        )
        normalization = float(data.get("normalization_reference_uj", 0.0))
        if not math.isfinite(normalization) or normalization <= 0:
            raise ValueError("normalization_reference_uj must be finite and positive")
    return EnergyCostProfile(
        path=source,
        sha256=hashlib.sha256(payload_bytes).hexdigest(),
        schema_version=int(schema_version),
        profile_id=str(data.get("profile_id", source.stem)),
        paper_eligible=paper_eligible,
        weights_uj=weights,
        sources=sources,
        evidence_classes=evidence_classes,
        event_weights_uj=event_weights,
        event_sources=event_sources,
        event_evidence_classes=event_evidence,
        normalization_reference_uj=normalization,
        provenance=dict(data.get("provenance") or {}),
    )


__all__ = ["EVENT_NAMES", "EnergyCostProfile", "load_energy_cost_profile"]
