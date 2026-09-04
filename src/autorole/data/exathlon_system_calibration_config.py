"""Frozen boundary for the Exathlon system-level calibration development matrix."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.exathlon-system-robust-calibration-development.v1"
CONFIG_SHA256 = "4bd5868897922f2e8798b49a78d3f5de8d25f9d217cbb4a1b01e35b03d76f056"
CASE_IDS = ("app3_cpu81_crash", "app5_cpu82_delay")
REPRESENTATIONS = ("one_sided_low_idle_level", "causal_ewma_low_idle_alpha010")
INHERITED_REFERENCES = (
    "frozen_commissioning_per_node_q99",
    "rolling_per_node_512_q99",
    "battledim_frozen_stochastic_global_q99_eta005_p1",
)
NEW_MECHANISMS = (
    "rolling_system_max_512_q99",
    "stochastic_system_max_q99_eta005",
    "peer_protected_familywise_stochastic_q997491_eta005",
    "frozen_page_cusum_q75_system_q99",
)
PRIVILEGED_DIAGNOSTICS = (
    "label_excluded_rolling_per_node_512_q99",
    "full_trace_non_anomalous_robust_scale",
)
ALL_MECHANISMS = INHERITED_REFERENCES + NEW_MECHANISMS + PRIVILEGED_DIAGNOSTICS


def _load(raw: bytes) -> dict[str, Any]:
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("Exathlon system-calibration config bytes changed")
    value = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Exathlon system-calibration schema is unsupported")
    if tuple(row["case_id"] for row in value.get("cases", ())) != CASE_IDS:
        raise ValueError("Exathlon system-calibration case roster changed")
    if tuple(value["representations"]["parallel"]) != REPRESENTATIONS:
        raise ValueError("Exathlon system-calibration representation roster changed")
    mechanisms = value["parallel_mechanisms"]
    if tuple(mechanisms["inherited_references"]) != INHERITED_REFERENCES:
        raise ValueError("Exathlon inherited reference roster changed")
    if tuple(mechanisms["new_families"]) != NEW_MECHANISMS:
        raise ValueError("Exathlon new mechanism roster changed")
    if tuple(mechanisms["privileged_diagnostics"]) != PRIVILEGED_DIAGNOSTICS:
        raise ValueError("Exathlon privileged diagnostic roster changed")
    calibration = value["calibration"]
    expected = (1.0 - float(calibration["target_system_false_positive_rate"])) ** 0.25
    if abs(float(calibration["familywise_per_node_quantile"]) - expected) > 1e-15:
        raise ValueError("Exathlon familywise node quantile is inconsistent")
    if value["data_semantics"]["commissioning_duration_seconds"] != 60:
        raise ValueError("Exathlon commissioning cut changed")
    if tuple(value["selection"]["selectable_new_families"]) != NEW_MECHANISMS:
        raise ValueError("Exathlon selection roster changed")
    return value


def load_exathlon_system_calibration_config_text(text: str) -> dict[str, Any]:
    return _load(text.encode("utf-8"))


def load_exathlon_system_calibration_config(path: str | Path) -> dict[str, Any]:
    return _load(Path(path).read_bytes())


__all__ = [
    "ALL_MECHANISMS",
    "CASE_IDS",
    "CONFIG_SHA256",
    "INHERITED_REFERENCES",
    "NEW_MECHANISMS",
    "PRIVILEGED_DIAGNOSTICS",
    "REPRESENTATIONS",
    "load_exathlon_system_calibration_config",
    "load_exathlon_system_calibration_config_text",
]
