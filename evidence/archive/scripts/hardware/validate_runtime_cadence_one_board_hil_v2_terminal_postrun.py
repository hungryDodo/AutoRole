#!/usr/bin/env python3
"""Read-only terminal validation of both retained cadence-HIL v2 passes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_ID = "autorole_runtime_cadence_one_board_hil_v2"
CONTRACT_PATH = ROOT / "configs/experiments/runtime_cadence_one_board_hil_v2.json"
RUNNER_PATH = ROOT / "scripts/hardware/run_runtime_cadence_one_board_hil_v2.py"
VALIDATOR_PATH = ROOT / "scripts/hardware/validate_runtime_cadence_one_board_hil_v2.py"
EXPECTED_BOUND_SHA256 = {
    "contract": "80ba8f74bb1ee54264497d661e7e151915d637c58a39cebdd4f8ffad060b6ba7",
    "runner": "60fd3714fae81d474391a14fd4560d8497ca9eb919c0b4f2ee9f40fa71d83508",
    "validator": "fbf13b8ae85fce0ebc05d2cebc748e607ebf0fb3b76b3037f865ae53d354c6ff",
    "source_snapshot_receipt": "0199f78e5d70a0da00cfaae07711edbf31e89c7de0f8d6d90186b56364e2ca2e",
    "build_manifest": "a178722e8e8283cae972a636bfa1533484512c3ad5def26e3e59edf35ed368ce",
    "joint_validation": "c143463f04cf1a11efc1d0bdc684b2e91249c1cec40fe778d276d5af9bf92626",
    "terminal_audit": "4096cea4660292ba0a2b9c170b056cd5264765dd8038aee7a9e6d33242e8315d",
}
RUN_PATHS = {
    "primary": ROOT / (
        ".researchops/state/experiments/"
        "runtime_cadence_one_board_hil_v2_2026-08-20/primary"
    ),
    "replay": ROOT / (
        ".researchops/state/experiments/"
        "runtime_cadence_one_board_hil_v2_2026-08-20/independent_replay_v1"
    ),
}
EXPECTED_RUN_SHA256 = {
    "primary": {
        "attempt_start.json": "e10725ea3ab3ecb52c57e6fe152c67e2d92964bf737e0c8a1db3351cd91640b4",
        "flash.json": "39484cb9d92a252fe1896b1715df1e40d1fd38d337cbd048e7d4762266608f1f",
        "flash_node_2.jlink": "077fbb456d13f05082133ea7171a5747bf0126829c51f33af28768e4f6807887",
        "result.json": "a7059480e2a2a03d5879b0f4b558f8109a304f8d0493c841608475242d4d876e",
        "serial.jsonl": "a15ae4e239b7f33efdeb13648805a544c3cce1f56626316830d6289c4fbcf4ef",
    },
    "replay": {
        "attempt_start.json": "32f25d7cdc28d93b83ae14f6adc9546756f99f87828534769e1813e6c5230c64",
        "flash.json": "12fe7c252b05cfaf125341cc09bc19d490bd6b8bcd20c7e051c963de0dfb6e5d",
        "flash_node_2.jlink": "077fbb456d13f05082133ea7171a5747bf0126829c51f33af28768e4f6807887",
        "result.json": "82caea93da91d2a7b3fddd723446e26e8c347f3523271332308a80c07b48d88d",
        "serial.jsonl": "d46492e92a640f728027daa5097d8eb0ec7a104bb1a9b1249df2bb1d374304f3",
    },
}
EXPECTED_NAMES = frozenset(EXPECTED_RUN_SHA256["primary"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"retained cadence HIL v2 JSON is not an object: {path}")
    return value


def _module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load retained cadence HIL v2 module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_frozen_validator() -> ModuleType:
    for name, path in (
        ("contract", CONTRACT_PATH),
        ("runner", RUNNER_PATH),
        ("validator", VALIDATOR_PATH),
    ):
        if _sha256(path) != EXPECTED_BOUND_SHA256[name]:
            raise ValueError(f"cadence HIL v2 frozen {name} identity mismatch")
    validator = _module("runtime_cadence_hil_v2_frozen_validator", VALIDATOR_PATH)
    contract = _load_json(CONTRACT_PATH)
    receipt_row = contract.get("source_snapshot_receipt")
    if not isinstance(receipt_row, dict) or set(receipt_row) != {"path", "sha256"}:
        raise ValueError("cadence HIL v2 snapshot receipt row mismatch")
    receipt_path = ROOT / str(receipt_row["path"])
    if _sha256(receipt_path) != EXPECTED_BOUND_SHA256["source_snapshot_receipt"]:
        raise ValueError("cadence HIL v2 snapshot receipt identity mismatch")
    receipt = _load_json(receipt_path)
    entries = receipt.get("entries")
    if not isinstance(entries, list):
        raise ValueError("cadence HIL v2 snapshot entries are absent")
    snapshots: dict[Path, Path] = {}
    for row in entries:
        if not isinstance(row, dict) or set(row) != {
            "active_path", "snapshot_path", "sha256"
        }:
            raise ValueError("cadence HIL v2 snapshot row mismatch")
        active = (ROOT / str(row["active_path"])).resolve()
        snapshot = ROOT / str(row["snapshot_path"])
        if (
            snapshot.is_symlink()
            or not snapshot.is_file()
            or _sha256(snapshot) != row["sha256"]
            or active in snapshots
        ):
            raise ValueError("cadence HIL v2 snapshot member mismatch")
        snapshots[active] = snapshot

    original_sha256 = validator._sha256

    def snapshot_aware_sha256(path: Path) -> str:
        snapshot = snapshots.get(path.resolve())
        return _sha256(snapshot) if snapshot is not None else original_sha256(path)

    validator._sha256 = snapshot_aware_sha256
    parser_path = snapshots.get(
        (ROOT / "src/autorole/hardware/runtime_cadence_hil_v2.py").resolve()
    )
    evidence_path = snapshots.get(
        (ROOT / "src/autorole/hardware/runtime_cadence_evidence_v2.py").resolve()
    )
    if parser_path is None or evidence_path is None:
        raise ValueError("cadence HIL v2 snapshot omits validator dependencies")
    parser = _module("runtime_cadence_hil_v2_snapshot_parser", parser_path)
    evidence = _module("runtime_cadence_hil_v2_snapshot_evidence", evidence_path)
    validator.load_capture_jsonl = parser.load_capture_jsonl
    validator.validate_cadence_capture = parser.validate_cadence_capture
    validator.contract_firmware_sources = evidence.contract_firmware_sources
    validator.validate_built_firmware_sources = evidence.validate_built_firmware_sources
    return validator


def _validate_exact_output_roster(run_name: str) -> None:
    output = RUN_PATHS[run_name]
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"retained cadence HIL v2 {run_name} directory is unsafe")
    if {path.name for path in output.iterdir()} != EXPECTED_NAMES:
        raise ValueError(f"retained cadence HIL v2 {run_name} roster mismatch")
    for name, expected in EXPECTED_RUN_SHA256[run_name].items():
        path = output / name
        if path.is_symlink() or not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"retained cadence HIL v2 {run_name} {name} mismatch")


def validate_all() -> dict[str, object]:
    evidence_paths = {
        "build_manifest": ROOT / (
            ".researchops/state/engineering/runtime_cadence_one_board_hil_v2_20260820/"
            "artifacts/node2/build_manifest.json"
        ),
        "joint_validation": ROOT / (
            ".researchops/state/audits/"
            "runtime_cadence_one_board_hil_v2_joint_validation_20260820.json"
        ),
        "terminal_audit": ROOT / (
            ".researchops/state/audits/"
            "runtime_cadence_one_board_hil_v2_terminal_audit_20260820.json"
        ),
    }
    for name, path in evidence_paths.items():
        if _sha256(path) != EXPECTED_BOUND_SHA256[name]:
            raise ValueError(f"cadence HIL v2 {name} identity mismatch")
    validator = _load_frozen_validator()
    contract = validator._load_contract()
    for run_name in ("primary", "replay"):
        _validate_exact_output_roster(run_name)
    validations = {
        run_name: validator.validate_run(contract, run_name)
        for run_name in ("primary", "replay")
    }
    stable_keys = (
        "decision", "ticks", "sample_ticks", "inference_ticks",
        "held_input_inference_ticks", "dispatch_ticks", "ledger_bytes",
        "final_schedule_generation", "wall_hz", "profile_hz",
        "clock_domains", "radio_boundary",
    )
    if any(
        validations["primary"][key] != validations["replay"][key]
        for key in stable_keys
    ):
        raise ValueError("cadence HIL v2 terminal invariants differ")
    return {
        "schema": "autorole.runtime-cadence-one-board-hil.terminal-postrun.v2",
        "contract_id": CONTRACT_ID,
        "contract_sha256": EXPECTED_BOUND_SHA256["contract"],
        "runs": validations,
        "terminal_decision": "PASS_RUNTIME_CADENCE_ONE_BOARD_HIL_V2",
        "third_run_allowed": False,
        "hardware_mutated_by_validator": False,
        "claim_boundary": {
            "wall_clock_no_rf_cadence_gate_supported": True,
            "rf_execution_supported": False,
            "role_task_energy_pareto_claim_supported": False,
            "paper_eligible": False,
        },
    }


def main() -> int:
    print(json.dumps(validate_all(), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
