"""Frozen config boundary for the Exathlon four-trace held-value evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import yaml


SCHEMA = "autorole.exathlon-cpu-contention-held-value-evaluation.v2"
CONFIG_SHA256 = "4658d395053945cc80b406e00086696d07986ebbcbc402bd6028fa139010c587"
CASE_IDS = (
    "app8_cpu77_multi",
    "app9_cpu78_multi",
    "app10_cpu79_multi",
    "app1_cpu80_multi",
)
TRACES = (
    "8_4_1000000_77",
    "9_4_1000000_78",
    "10_4_1000000_79",
    "1_4_1000000_80",
)
ARM_IDS = (
    "selected_ewma_system_stochastic",
    "control_ewma_system_rolling",
    "control_ewma_node_rolling",
    "control_ewma_mean_coverage_stochastic",
    "ablation_one_sided_system_stochastic",
    "diagnostic_ewma_peer_protected",
    "control_ewma_frozen_node",
    "privileged_ewma_label_excluded",
    "privileged_ewma_full_clean",
)
EXPECTED_BLOBS = (
    (81_666_949, "18a5bfc0c2ecd5e7caab26ff21a6d68a9646681f"),
    (81_431_063, "141eb0b41c317538d53ff374e662ce9c005c8e1e"),
    (72_882_315, "31fb69b1517d029fd116e4dc91d0ac15511b8cf4"),
    (76_025_551, "a8fadfb838f3184cc33c6b0af39304e79256a0aa"),
)


def _load(raw: bytes) -> dict[str, Any]:
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("Exathlon held-value config bytes changed")
    value = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Exathlon held-value schema is unsupported")
    cases = value.get("cases", ())
    if tuple(row["case_id"] for row in cases) != CASE_IDS:
        raise ValueError("Exathlon held-value case roster changed")
    if tuple(row["trace"] for row in cases) != TRACES:
        raise ValueError("Exathlon held-value trace roster changed")
    identities = tuple(
        (int(row["archive_bytes"]), str(row["archive_git_blob_sha1"])) for row in cases
    )
    if identities != EXPECTED_BLOBS or any(
        re.fullmatch(r"[0-9a-f]{40}", digest) is None for _, digest in identities
    ):
        raise ValueError("Exathlon held-value Git blob identities changed")
    if tuple(row["arm_id"] for row in value.get("arms", ())) != ARM_IDS:
        raise ValueError("Exathlon held-value arm roster changed")
    parent = value["parent"]
    if (
        parent["selected_representation"] != "causal_ewma_low_idle_alpha010"
        or parent["selected_mechanism"] != "stochastic_system_max_q99_eta005"
        or parent["selected_parameters"]
        != {"alpha": 0.10, "system_quantile": 0.99, "eta": 0.05}
    ):
        raise ValueError("Exathlon held-value selection changed")
    gate = value["gate"]
    if gate["candidate_arm"] != ARM_IDS[0] or tuple(gate["primary_reference_arms"]) != (
        ARM_IDS[1],
        ARM_IDS[3],
    ):
        raise ValueError("Exathlon held-value gate references changed")
    repair = value.get("infrastructure_repair", {})
    boundaries = value["boundaries"]
    if (
        repair.get("failed_v1_config_sha256")
        != "8a14784f05206362d88efcd8d3d7d78dbeaff74c000bf075a1ba12596f974d47"
        or repair.get("failed_execution_commit")
        != "67833f0f916df1ea29fda676ebf4b437f162ee2d"
        or repair.get("labels_or_arm_outputs_used_to_choose_repair") is not False
        or repair.get("method_arms_parameters_cases_intervals_and_gate_changed_after_values_opened")
        is not False
        or not boundaries[
            "method_arms_parameters_cases_intervals_and_gate_were_frozen_before_archive_values"
        ]
        or not boundaries[
            "timestamp_only_infrastructure_repair_was_frozen_after_first_value_load_failed"
        ]
    ):
        raise ValueError("Exathlon held-value infrastructure repair boundary changed")
    return value


def load_exathlon_held_calibration_config_text(text: str) -> dict[str, Any]:
    return _load(text.encode("utf-8"))


def load_exathlon_held_calibration_config(path: str | Path) -> dict[str, Any]:
    return _load(Path(path).read_bytes())


__all__ = [
    "ARM_IDS",
    "CASE_IDS",
    "CONFIG_SHA256",
    "EXPECTED_BLOBS",
    "TRACES",
    "load_exathlon_held_calibration_config",
    "load_exathlon_held_calibration_config_text",
]
