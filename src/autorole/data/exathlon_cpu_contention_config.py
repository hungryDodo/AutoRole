"""Frozen config boundary for the Exathlon CPU-contention root-cause matrix."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

from autorole.data.exathlon_robust_quantile_config import (
    LEGAL_MECHANISMS,
    PRIVILEGED_MECHANISMS,
)


SCHEMA = "autorole.exathlon-cpu-contention-signal-matrix.v1"
CONFIG_SHA256 = "0c21512ac428944a8402bdbd0ad2239bd0afba380185d6bdd4f26ebbf268e43e"
REPRESENTATIONS = (
    "absolute_level",
    "one_sided_low_idle_level",
    "peer_median_deficit_all_node",
    "causal_ewma_low_idle_alpha010",
    "absolute_first_difference_per_second",
)
CASE_IDS = ("app3_cpu81_crash", "app5_cpu82_delay")


def _load(raw: bytes) -> dict[str, Any]:
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("Exathlon CPU-contention config bytes changed")
    value = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Exathlon CPU-contention config schema is unsupported")
    if tuple(row["case_id"] for row in value.get("cases", ())) != CASE_IDS:
        raise ValueError("Exathlon CPU-contention case roster changed")
    if tuple(value["representations"]["parallel"]) != REPRESENTATIONS:
        raise ValueError("Exathlon CPU-contention representation roster changed")
    if value["representations"]["primary"] != "one_sided_low_idle_level":
        raise ValueError("Exathlon CPU-contention primary representation changed")
    if tuple(value["parallel_mechanisms"]["legal"]) != LEGAL_MECHANISMS:
        raise ValueError("Exathlon CPU-contention legal mechanisms changed")
    if tuple(value["parallel_mechanisms"]["privileged_diagnostics"]) != PRIVILEGED_MECHANISMS:
        raise ValueError("Exathlon CPU-contention privileged mechanisms changed")
    semantics = value["data_semantics"]
    if semantics["target_anomaly_types"] != ["cpu_contention"]:
        raise ValueError("Exathlon CPU-contention target changed")
    if semantics["commissioning_duration_seconds"] != 60:
        raise ValueError("Exathlon CPU-contention commissioning cut changed")
    return value


def load_exathlon_cpu_contention_config_text(text: str) -> dict[str, Any]:
    return _load(text.encode("utf-8"))


def load_exathlon_cpu_contention_config(path: str | Path) -> dict[str, Any]:
    return _load(Path(path).read_bytes())


__all__ = [
    "CASE_IDS",
    "CONFIG_SHA256",
    "REPRESENTATIONS",
    "load_exathlon_cpu_contention_config",
    "load_exathlon_cpu_contention_config_text",
]
