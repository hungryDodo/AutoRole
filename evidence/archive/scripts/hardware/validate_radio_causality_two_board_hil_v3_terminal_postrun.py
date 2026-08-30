#!/usr/bin/env python3
"""Read-only terminal validation for the consumed radio-causality v3 Gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_ID = "autorole_radio_causality_two_board_hil_v3"
CONTRACT_SHA256 = "a41df272d91536edc4a3aa85f8b3b3c72714aae2b9a0819f8686001102f67ca6"
PASS_DECISION = "PASS_RADIO_CAUSALITY_TWO_BOARD_HIL_V3"
CONTRACT_PATH = ROOT / "configs/experiments/radio_causality_two_board_hil_v3.json"
EVIDENCE = ROOT / (
    ".researchops/state/engineering/radio_causality_two_board_hil_v3_20260820"
)
SNAPSHOT_RECEIPT = EVIDENCE / "source_snapshot_receipt.json"
MATERIALIZATION_RECEIPT = EVIDENCE / "contract_materialization_receipt.json"
TERMINAL_AUDIT = ROOT / (
    ".researchops/state/audits/"
    "radio_causality_two_board_hil_v3_terminal_audit_20260820.json"
)
BOUND_SHA256 = {
    "snapshot_receipt": "d4f899866acdec4f1fcf01da7f9803b24d56f8b41170efd86f7be448ba26e66f",
    "materialization_receipt": "dbae6490e2979414b832e0d77240a461cd0b23e433006649fcd2766feb9b02a8",
    "terminal_audit": "d1dbb4a368850667c3df30a730c87ca63886165ba71e0da2d09d449c726a6420",
}
BUILD_MANIFEST_SHA256 = {
    "receiver": "81274f0a88bd1aed5ea322656c9692442da321ce251cca0d906aed0c0a03d9d3",
    "stimulus": "1107e856e85b429d5155ce561eb63e1c7dec5d4e98273eb8421a7b0ef718b3d8",
    "control": "f62596110471ba0f276a79c023113664247b41249248914edfadf36027e57e4e",
    "default_regression": "a6f4b40182d7a8e5c19a84f24d886ea61d44b56e2dfd10a1a66e5d4c12c4c83d",
    "cadence_regression": "998a4272d3439429525d065bddcb6a8b0a62108761df21a5e833a411db22142e",
}
PRIMARY_SHA256 = {
    "attempt.json": "62bfb85001a5576ffb6f7339533437998023515da227202291462d86fc9af85d",
    "flash_node_0.jlink": "22384ca32bd59c2cea34e8106e573601451c2ff457c082cd56a5ab623f2bec21",
    "flash_node_0.json": "8258bf744aa7ba733b2cf67ef8d9c705a0fd317dbc5535e0ed89054938247e43",
    "flash_node_1.jlink": "27e8d42de49e27fe2249da27ba3b502e38c90cd2c430dcead1fb20ce1684838f",
    "flash_node_1.json": "4f63e9f9d4017b6e13087ede0d09c9493c05b7d4bc65e3eec6b0f375f8d2d13c",
    "invocation.json": "fd03a85fc4992b0afbd2498d266de5e78783a75202ccf029dbee5550ccee5bf6",
    "result.json": "f2663f3a7e95b27a30cbbc602878f097f48e9b10eb354e4ffab193ef25bfc7b9",
    "serial.jsonl": "9343f075edfc61533fce114f3f5c53eece6ec6fed6d01cece31b71ddae773aa0",
    "serial_epoch.json": "b1bd292ac8f3f46697d0c8fbe1bdb4d65dbfcf2b0851ef3ce334a7b5aca3853a",
    "start_node_0.jlink": "3cf251e39af407a1a9112cbabc51ddc83a0665849171b55bb1fba1530bee45f2",
    "start_node_0.json": "20768e276e5ed9f43176ff331302ce580036ff15a63621e41e899ed8c6e19eba",
    "start_node_1.jlink": "cdc408dc466e402bad8b8ca5cc79cba7c1e76d75135483fce006a6d2f0799ace",
    "start_node_1.json": "4776f90679a7f5a76ea0df6c630d3ffe28ecdbb4b64183d8da32309d5e7bde08",
}
REPLAY_SHA256 = {
    "attempt.json": "543d5c3f3d9ad868d18e082cb2b9dd31762c362d2768bed07af71e5710e0e7a2",
    "flash_node_0.jlink": "22384ca32bd59c2cea34e8106e573601451c2ff457c082cd56a5ab623f2bec21",
    "flash_node_0.json": "a3df943ec714341a4a8864c5c02db982e10fa6451a21a38f773954d89fa2b9d4",
    "flash_node_1.jlink": "27e8d42de49e27fe2249da27ba3b502e38c90cd2c430dcead1fb20ce1684838f",
    "flash_node_1.json": "34b19f52b270a1099d7b9d13f1e8f08db8069bbe7ea2af888eb810cf762371ef",
    "invocation.json": "201f6a5fb5d5dab2ba073f9229a36cd1954e7773585f0f017e413772cf6612f5",
    "result.json": "5642cf8dc520c08e4c202ae9f5ca1470c6059bbd17c465a2bafa16da3f977e21",
    "retained_primary_validation.json": "b85183d8bb5cd1b41a45370ff60f28a290ec5fc43e0161bfd0c145e570bbfa29",
    "serial.jsonl": "d161f95d3727ebd6555ba9e79cada72b71827415c767158a44ab1c18258dcca5",
    "serial_epoch.json": "d7086aede6dd2d375b24faf814c909c992e55cfc30bcb39714fd95e427738e7e",
    "start_node_0.jlink": "a52a250d556b7f83553da2ab71fc264869e347157a48c2d2c4d66ed42139ebaa",
    "start_node_0.json": "c08d701b4cb293b6384fb6654b21fa16ed807ca034ac62a87416a7aa045a1b75",
    "start_node_1.jlink": "b908878832618e51fe1d2daaba01ba88b690820a5739dcc168d1aa24c49e9b96",
    "start_node_1.json": "bec384d8f8434bacc63f0d60a3f2210b4ab74493384ce3a9f4bed2d228bc4d0a",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object
    )
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _safe_path(relative: str) -> Path:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise ValueError(f"unsafe retained path: {relative}")
    return ROOT.joinpath(*pure.parts)


def _require_file(path: Path, expected: str, size: int | None = None) -> None:
    if (
        path.is_symlink() or not path.is_file()
        or (size is not None and path.stat().st_size != size)
        or _sha256(path) != expected
    ):
        raise ValueError(f"retained file mismatch: {path}")


def _validate_output_roster(root: Path, expected: dict[str, str]) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"unsafe output directory: {root}")
    if {path.name for path in root.iterdir()} != set(expected):
        raise ValueError(f"output roster mismatch: {root}")
    for name, digest in expected.items():
        _require_file(root / name, digest)


def _validate_snapshot() -> Path:
    _require_file(SNAPSHOT_RECEIPT, BOUND_SHA256["snapshot_receipt"])
    receipt = _json(SNAPSHOT_RECEIPT)
    members = receipt.get("members")
    if (
        receipt.get("contract_id") != CONTRACT_ID
        or receipt.get("member_count") != 95
        or not isinstance(members, list) or len(members) != 95
    ):
        raise ValueError("source snapshot receipt schema mismatch")
    snapshot = _safe_path(str(receipt.get("snapshot_root")))
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("source snapshot root mismatch")
    expected_names: set[str] = set()
    for row in members:
        if not isinstance(row, dict) or set(row) != {"path", "sha256", "size_bytes"}:
            raise ValueError("source snapshot member schema mismatch")
        relative = str(row["path"])
        pure = PurePosixPath(relative)
        if pure.is_absolute() or not pure.parts or ".." in pure.parts:
            raise ValueError("source snapshot member path mismatch")
        if relative in expected_names:
            raise ValueError("duplicate source snapshot member")
        expected_names.add(relative)
        _require_file(snapshot.joinpath(*pure.parts), str(row["sha256"]), int(row["size_bytes"]))
    actual_names = {
        path.relative_to(snapshot).as_posix()
        for path in snapshot.rglob("*") if path.is_file() or path.is_symlink()
    }
    if actual_names != expected_names:
        raise ValueError("source snapshot exact roster mismatch")
    return snapshot


def _load_snapshot_retained(snapshot: Path):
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


def _validate_frozen_inputs(contract: dict[str, Any]) -> None:
    _require_file(
        MATERIALIZATION_RECEIPT, BOUND_SHA256["materialization_receipt"]
    )
    materialization = _json(MATERIALIZATION_RECEIPT)
    if (
        materialization.get("contract_id") != CONTRACT_ID
        or materialization.get("contract_sha256") != CONTRACT_SHA256
        or materialization.get("mode") != "frozen_pending_wrapper_pin"
        or materialization.get("hardware_mutated") is not False
    ):
        raise ValueError("materialization receipt semantics mismatch")
    artifacts = contract.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(BUILD_MANIFEST_SHA256):
        raise ValueError("contract artifact roles mismatch")
    for role, expected_manifest in BUILD_MANIFEST_SHA256.items():
        artifact = artifacts[role]
        manifest_row = artifact.get("build_manifest")
        if not isinstance(manifest_row, dict):
            raise ValueError(f"build manifest row missing: {role}")
        manifest_path = _safe_path(str(manifest_row.get("path")))
        if manifest_row.get("sha256") != expected_manifest:
            raise ValueError(f"contract build manifest identity mismatch: {role}")
        _require_file(manifest_path, expected_manifest)
        files = artifact.get("files")
        if not isinstance(files, list):
            raise ValueError(f"artifact files missing: {role}")
        for row in files:
            if not isinstance(row, dict):
                raise ValueError(f"artifact row malformed: {role}")
            _require_file(
                _safe_path(str(row.get("path"))), str(row.get("sha256")),
                int(row.get("size_bytes")),
            )


def validate_all() -> dict[str, object]:
    _require_file(CONTRACT_PATH, CONTRACT_SHA256)
    _require_file(TERMINAL_AUDIT, BOUND_SHA256["terminal_audit"])
    _validate_output_roster(EVIDENCE / "primary", PRIMARY_SHA256)
    _validate_output_roster(EVIDENCE / "replay", REPLAY_SHA256)
    snapshot = _validate_snapshot()
    contract = _json(CONTRACT_PATH)
    _validate_frozen_inputs(contract)
    retained = _load_snapshot_retained(snapshot)
    outputs, decision = retained.validate_all(contract, CONTRACT_SHA256)
    audit = _json(TERMINAL_AUDIT)
    if (
        decision != PASS_DECISION
        or outputs["primary"]["decision"] != PASS_DECISION
        or outputs["replay"]["decision"] != PASS_DECISION
        or audit.get("terminal_decision") != PASS_DECISION
        or audit.get("radio_causality_contract_pass_supported") is not True
        or audit.get("role_task_energy_pareto_claim_supported") is not False
        or audit.get("paper_eligible") is not False
        or audit.get("primary_slot_consumed") is not True
        or audit.get("replay_slot_consumed") is not True
        or audit.get("third_run_allowed") is not False
    ):
        raise ValueError("terminal decision semantics mismatch")
    return {
        "schema": "autorole.radio-causality-two-board-hil.terminal-postrun.v3",
        "contract_id": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "retained_outputs": outputs,
        "terminal_decision": PASS_DECISION,
        "radio_causality_contract_pass_supported": True,
        "role_task_energy_pareto_claim_supported": False,
        "paper_eligible": False,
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
