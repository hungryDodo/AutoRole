"""Frozen boundary for the Exathlon robust-quantile exploratory pilot."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.exathlon-robust-quantile-exploratory.v1"
CONFIG_SHA256 = "a365f1958bf3d3b33d1f95b8145e1d1c42a13d3a74d635e2e1337b44ecbc904c"
LEGAL_MECHANISMS = (
    "frozen_commissioning_per_node_q99",
    "rolling_per_node_512_q99",
    "battledim_frozen_stochastic_per_node_q99_eta020_p1",
    "battledim_frozen_stochastic_global_q99_eta005_p1",
    "hard_reject_per_node_512_q99",
    "winsor_per_node_512_q99_cap2",
)
PRIVILEGED_MECHANISMS = (
    "label_excluded_rolling_per_node_512_q99",
    "full_trace_non_anomalous_robust_scale",
)


def _load(raw: bytes) -> dict[str, Any]:
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("Exathlon exploratory config bytes changed")
    value = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Exathlon exploratory config schema is unsupported")
    if tuple(value["parallel_mechanisms"]["legal"]) != LEGAL_MECHANISMS:
        raise ValueError("Exathlon legal mechanism roster changed")
    if tuple(value["parallel_mechanisms"]["privileged_diagnostics"]) != PRIVILEGED_MECHANISMS:
        raise ValueError("Exathlon privileged mechanism roster changed")
    if len(value.get("cases", ())) != 6 or len({row["case_id"] for row in value["cases"]}) != 6:
        raise ValueError("Exathlon case roster changed")
    return value


def load_exathlon_robust_config_text(text: str) -> dict[str, Any]:
    return _load(text.encode("utf-8"))


def load_exathlon_robust_config(path: str | Path) -> dict[str, Any]:
    return _load(Path(path).read_bytes())


__all__ = [
    "CONFIG_SHA256",
    "LEGAL_MECHANISMS",
    "PRIVILEGED_MECHANISMS",
    "load_exathlon_robust_config",
    "load_exathlon_robust_config_text",
]
