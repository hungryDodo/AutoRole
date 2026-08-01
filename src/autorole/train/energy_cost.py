"""Provenance-checked energy coefficients for realized continuous-role actions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import yaml

from autorole.models.role_decoder import ACTION_NAMES


@dataclass(frozen=True)
class EnergyCostProfile:
    path: Path
    sha256: str
    profile_id: str
    paper_eligible: bool
    weights_uj: tuple[float, ...]
    sources: tuple[str, ...]
    provenance: dict

    def as_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "path": str(self.path),
            "sha256": self.sha256,
            "paper_eligible": self.paper_eligible,
            "action_names": list(ACTION_NAMES),
            "weights_uj": list(self.weights_uj),
            "sources": dict(zip(ACTION_NAMES, self.sources)),
            "provenance": self.provenance,
        }


def load_energy_cost_profile(
    path: str | Path, *, allow_provisional: bool = False
) -> EnergyCostProfile:
    source = Path(path)
    payload_bytes = source.read_bytes()
    data = yaml.safe_load(payload_bytes) or {}
    if data.get("schema") != "autorole.energy-cost-profile" or data.get("schema_version") != 1:
        raise ValueError("unsupported energy-cost profile schema")
    paper_eligible = bool(data.get("paper_eligible", False))
    if not paper_eligible and not allow_provisional:
        raise ValueError(
            "energy-cost profile is provisional; pass allow_provisional only for exploratory runs"
        )
    components = data.get("components_uj") or {}
    if set(components) != set(ACTION_NAMES):
        raise ValueError(f"components_uj must contain exactly {list(ACTION_NAMES)}")
    weights = []
    sources = []
    for name in ACTION_NAMES:
        row = components[name]
        value = float(row["value"])
        provenance = str(row.get("source", "")).strip()
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"energy component {name} must be finite and non-negative")
        if not provenance:
            raise ValueError(f"energy component {name} is missing source provenance")
        weights.append(value)
        sources.append(provenance)
    if not sum(weights):
        raise ValueError("energy-cost profile must contain at least one positive component")
    return EnergyCostProfile(
        path=source,
        sha256=hashlib.sha256(payload_bytes).hexdigest(),
        profile_id=str(data.get("profile_id", source.stem)),
        paper_eligible=paper_eligible,
        weights_uj=tuple(weights),
        sources=tuple(sources),
        provenance=dict(data.get("provenance") or {}),
    )


__all__ = ["EnergyCostProfile", "load_energy_cost_profile"]
