#!/usr/bin/env python3
"""Read-only terminal validation for the consumed radio-causality v1 Gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_ID = "autorole_radio_causality_two_board_hil_v1"
CONTRACT_SHA256 = "eb3b5be6ed668f0caff9a6d157668f484540f8d939f6dc43728cadbd18dc2b87"
CONTRACT_PATH = ROOT / "configs/experiments/radio_causality_two_board_hil_v1.json"
EVIDENCE = ROOT / (
    ".researchops/state/engineering/radio_causality_two_board_hil_v1_20260820"
)
PRIMARY = EVIDENCE / "primary"
REPLAY = EVIDENCE / "replay"
SNAPSHOT_RECEIPT = EVIDENCE / "source_snapshot_receipt.json"
PRIMARY_VALIDATION = ROOT / (
    ".researchops/state/audits/"
    "radio_causality_two_board_hil_v1_primary_validation_20260820.json"
)
REPLAY_FAILURE = ROOT / (
    ".researchops/state/audits/"
    "radio_causality_two_board_hil_v1_replay_invocation_failure_20260820.json"
)
TERMINAL_AUDIT = ROOT / (
    ".researchops/state/audits/"
    "radio_causality_two_board_hil_v1_terminal_audit_20260820.json"
)
BOUND_SHA256 = {
    "snapshot_receipt": "05b7dce9a7cfed7793142d15c305c65dad3df33fc4273e2dcc20b70a77ca5184",
    "primary_validation": "0c0ad964f339221cd137fa53b4593255056c5bb423d4eca50371180f87fae3a2",
    "replay_failure": "64727b3829f94ab01498b8e3553dbfcf12f01ce173f3a6873dfbd473fb1bf2c5",
    "terminal_audit": "cd71aead884b23c48fddd0409cea63ade5c9e42e1ab070627e43ec848f574b7e",
}
PRIMARY_SHA256 = {
    "attempt.json": "010cc5f765045dd8394b8907adbe8f7b7f4a32359cc23e75f14598e695b52858",
    "flash_node_0.jlink": "84709f928c9e909d967a88f9b63e1c12aa1ca9714e3fc31584a9c2743b86cc22",
    "flash_node_0.json": "364aed2a95b9a2e98e6a424abd66b239f6af283c4ef4ebca3d180ad428335af5",
    "flash_node_1.jlink": "e7b96ccac42359c4532e51c29983a3856ea9d4a010859269ac455dc97b80dc60",
    "flash_node_1.json": "ee8b4e2fd23028dc9f055aae58e9c281c79f1dc63a2feeb7ce544df418b9a29b",
    "result.json": "d4c4da2906bc2be365e3e64e00bce7036ff3089049100c72e8d78bae7aee7728",
    "serial.jsonl": "f32d60b6ca50ce29c29989df8723a195553b84c796eed92159464b40f53c6ca4",
    "serial_epoch.json": "08720b1e8a8e7817873c8051bbc3cdfb960c9386bc12b8b714306cb0806ed601",
    "start_node_0.jlink": "7a3e54a3dea6208f326e7f84ef5fe9b0ab79c253a056766d5e3a32ca959d8a24",
    "start_node_0.json": "f1313474972e06875bef9af8173438a0d49f4401154ef34adebe39eded4e1db6",
    "start_node_1.jlink": "b253d068d247aa3e14d282615d3b5ee5b70b36ed0e35771b272caa248cd889ce",
    "start_node_1.json": "db79df958e51da947d1661e4ec227cb5f8c26411c69ff6da07b5cd74ce7d536b",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _validate_snapshot() -> Path:
    if _sha256(SNAPSHOT_RECEIPT) != BOUND_SHA256["snapshot_receipt"]:
        raise ValueError("source snapshot receipt mismatch")
    receipt = _json(SNAPSHOT_RECEIPT)
    members = receipt.get("members")
    if (
        receipt.get("contract_id") != CONTRACT_ID
        or receipt.get("member_count") != 88
        or not isinstance(members, list) or len(members) != 88
    ):
        raise ValueError("source snapshot receipt schema mismatch")
    snapshot = ROOT / str(receipt["snapshot_root"])
    for row in members:
        path = snapshot / str(row["path"])
        if (
            path.is_symlink() or not path.is_file()
            or path.stat().st_size != row["size_bytes"]
            or _sha256(path) != row["sha256"]
        ):
            raise ValueError(f"source snapshot member mismatch: {path}")
    return snapshot


def _load_snapshot_validator(snapshot: Path):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(snapshot / "src"))
    from autorole.hardware import (  # pylint: disable=import-outside-toplevel
        radio_causality_independent_preflight as preflight,
    )
    from autorole.hardware import (  # pylint: disable=import-outside-toplevel
        radio_causality_retained as retained,
    )

    preflight.ROOT = ROOT
    return retained


def validate_all() -> dict[str, object]:
    if _sha256(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ValueError("frozen contract mismatch")
    expected_receipts = {
        PRIMARY_VALIDATION: BOUND_SHA256["primary_validation"],
        REPLAY_FAILURE: BOUND_SHA256["replay_failure"],
        TERMINAL_AUDIT: BOUND_SHA256["terminal_audit"],
    }
    for path, expected in expected_receipts.items():
        if path.is_symlink() or not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"terminal receipt mismatch: {path}")
    if PRIMARY.is_symlink() or not PRIMARY.is_dir():
        raise ValueError("primary output directory is unsafe")
    if {path.name for path in PRIMARY.iterdir()} != set(PRIMARY_SHA256):
        raise ValueError("primary output roster mismatch")
    for name, expected in PRIMARY_SHA256.items():
        path = PRIMARY / name
        if path.is_symlink() or not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"primary output mismatch: {name}")
    if REPLAY.exists() or REPLAY.is_symlink():
        raise ValueError("replay output must be absent after pre-hardware timeout")

    snapshot = _validate_snapshot()
    retained = _load_snapshot_validator(snapshot)
    contract = _json(CONTRACT_PATH)
    primary = retained.validate_output(contract, "primary", CONTRACT_SHA256)
    validation = _json(PRIMARY_VALIDATION)
    replay_failure = _json(REPLAY_FAILURE)
    audit = _json(TERMINAL_AUDIT)
    if (
        primary["decision"] != retained.FAIL_DECISION
        or validation.get("experiment_decision") != retained.FAIL_DECISION
        or replay_failure.get("decision") != "FAIL_STOP_REPLAY_PREFLIGHT_TIMEOUT"
        or replay_failure.get("replay_slot_consumed") is not True
        or audit.get("terminal_decision") != retained.FAIL_DECISION
        or audit.get("replay_slot_consumed") is not True
        or audit.get("third_run_allowed") is not False
    ):
        raise ValueError("terminal decision semantics mismatch")
    return {
        "schema": "autorole.radio-causality-two-board-hil.terminal-postrun.v1",
        "contract_id": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "primary": primary,
        "replay_decision": "FAIL_STOP_REPLAY_PREFLIGHT_TIMEOUT",
        "terminal_decision": retained.FAIL_DECISION,
        "primary_slot_consumed": True,
        "replay_slot_consumed": True,
        "third_run_allowed": False,
        "hardware_mutated_by_validator": False,
    }


def main() -> int:
    print(json.dumps(validate_all(), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
