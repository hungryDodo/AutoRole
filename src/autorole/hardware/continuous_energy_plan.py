"""Read-only planning contract for a continuous-role PPK2 experiment."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import yaml


CONDITIONS = (
    "marker_empty",
    "hold_cached_action",
    "update_same_latent",
    "update_small_l1",
    "update_medium_l1",
    "update_max_l1",
    "direct_action_replay",
    "latent_decode_replay",
    "constant_mean_action",
    "legacy_nearest_role",
)
EVENTS = (
    "received_message",
    "received_payload_element",
    "role_update",
    "role_switch_l1",
    "fault_recovery",
)
MARKERS = {
    "D0": "trial_gate",
    "D1": "sensing_active",
    "D2": "inference_active",
    "D3": "message_cpu_active",
    "D4": "mailbox_active",
    "D5": "role_update",
    "D6": "fault_or_digest_mismatch",
    "D7": "step_or_operator_batch",
}


def _mapping(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = data.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"continuous-role energy config is missing {name}")
    return value


def load_continuous_energy_plan(path: str | Path) -> dict:
    source = Path(path).resolve()
    payload_bytes = source.read_bytes()
    data = yaml.safe_load(payload_bytes) or {}
    if (
        data.get("schema") != "autorole.continuous-role-energy-experiment"
        or data.get("schema_version") != 1
    ):
        raise ValueError("unsupported continuous-role energy experiment schema")
    dut = _mapping(data, "dut")
    calibration = _mapping(data, "calibration")
    trajectory = _mapping(data, "trajectory")
    repetitions = _mapping(data, "repetitions")
    quality = _mapping(data, "quality")
    retention = _mapping(data, "retention")
    if (
        not isinstance(dut.get("node_id"), int)
        or not str(dut.get("board_target", "")).strip()
        or not str(dut.get("ppk2_serial", "")).strip()
        or not 1700 <= int(dut.get("source_voltage_mv", 0)) <= 3600
    ):
        raise ValueError("continuous-role energy DUT identity or voltage is invalid")
    if (
        trajectory.get("contract") != "continuous_role_trajectory_v1"
        or trajectory.get("steps") != 256
        or trajectory.get("split") != "val"
        or trajectory.get("role_latent_dim") != 5
        or trajectory.get("role_action_dim") != 5
        or trajectory.get("require_device_digest_match") is not True
    ):
        raise ValueError("continuous-role trajectory contract is invalid")
    if tuple(data.get("conditions") or ()) != CONDITIONS:
        raise ValueError("continuous-role conditions must match the v1 counterfactual set")
    if data.get("markers") != MARKERS:
        raise ValueError("continuous-role marker mapping must match the v1 contract")
    events = data.get("events")
    if not isinstance(events, Mapping) or set(events) != set(EVENTS):
        raise ValueError("continuous-role energy events are incomplete")
    if any(value != "unmeasured_disabled" for value in events.values()):
        raise ValueError("event energy must remain disabled before physical measurement")
    initial = repetitions.get("initial_power_cycles")
    maximum = repetitions.get("maximum_power_cycles")
    if initial != 3 or maximum != 5:
        raise ValueError("continuous-role experiment must start at 3 and stop by 5 cycles")
    if quality.get("selection_split") != "val":
        raise ValueError("continuous-role energy selection must not use test")
    if (
        retention.get("retain_raw_cycles") != 3
        or retention.get("require_hash_bound_summary_before_prune") is not True
    ):
        raise ValueError("continuous-role raw retention contract is invalid")

    if dut.get("firmware_load_route") != "onboard_jlink":
        raise ValueError("continuous-role firmware must use the onboard J-Link route")
    if (
        dut.get("firmware_load_policy") != "auto_once_then_semiautomated"
        or dut.get("manual_flash_fallback_allowed") is not True
    ):
        raise ValueError("continuous-role firmware load fallback policy is invalid")
    methods = tuple(calibration.get("accepted_validation_methods") or ())
    if methods != ("known_load", "official_app_crosscheck"):
        raise ValueError("unsupported PPK2 conversion-validation methods")

    blockers = []
    if dut.get("measurement_image_loaded_and_verified") is not True:
        if (
            dut.get("current_dk_readonly_attach_exhausted") is True
            and dut.get("replacement_known_good_dk_ready") is not True
        ):
            blockers.append(
                {"id": "replacement_known_good_dk_pending", "owner": "human"}
            )
        else:
            blockers.append(
                {"id": "measurement_image_not_loaded_and_verified", "owner": "agent"}
            )
    artifact = trajectory.get("integer_reference_artifact")
    if not artifact or not Path(str(artifact)).is_file():
        blockers.append({"id": "integer_trajectory_artifact_missing", "owner": "agent"})

    evidence_gates = []
    validation_method = calibration.get("selected_validation_method")
    validation_evidence = calibration.get("validation_evidence")
    conversion_validated = (
        validation_method in methods
        and validation_evidence
        and Path(str(validation_evidence)).is_file()
    )
    if not conversion_validated:
        evidence_gates.append("ppk2_conversion_validation_pending")
    if calibration.get("known_load_control_passed") is not True:
        evidence_gates.append("known_load_control_pending")
    if quality.get("noninferiority_delta") is None:
        evidence_gates.append("quality_noninferiority_margin_pending")
    return {
        "schema": "autorole.continuous-role-energy-plan",
        "schema_version": 1,
        "experiment_id": str(data.get("experiment_id", "")),
        "config": str(source),
        "config_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "ready_for_capture": not blockers,
        "ready_for_paper_evidence": not blockers and not evidence_gates,
        "paper_eligible_requested": data.get("paper_eligible") is True,
        "blockers": blockers,
        "evidence_gates": evidence_gates,
        "human_actions": [row["id"] for row in blockers if row["owner"] == "human"],
        "agent_actions": [row["id"] for row in blockers if row["owner"] == "agent"],
        "firmware_load_policy": dut.get("firmware_load_policy"),
        "repeatable_automatic_load_verified": dut.get(
            "repeatable_automatic_load_verified"
        )
        is True,
        "manual_flash_fallback_allowed": True,
        "current_dk_readonly_attach_exhausted": dut.get(
            "current_dk_readonly_attach_exhausted"
        )
        is True,
        "conditions": list(CONDITIONS),
        "events": list(EVENTS),
        "initial_power_cycles": initial,
        "maximum_power_cycles": maximum,
        "output_dir": str(data.get("output_dir", "")),
    }


__all__ = ["CONDITIONS", "EVENTS", "MARKERS", "load_continuous_energy_plan"]
