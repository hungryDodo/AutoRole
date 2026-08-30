#!/usr/bin/env python3
"""Read-only terminal validation for consumed radio-causality v2 evidence."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_ID = "autorole_radio_causality_two_board_hil_v2"
CONTRACT_SHA256 = "925b50508973d8f5e2b680b8b6291e5baeb7952d50efc6c78e1c7fb71240c236"
CONTRACT_PATH = ROOT / "configs/experiments/radio_causality_two_board_hil_v2.json"
EVIDENCE = ROOT / (
    ".researchops/state/engineering/radio_causality_two_board_hil_v2_20260820"
)
SNAPSHOT_RECEIPT = EVIDENCE / "source_snapshot_receipt.json"
TERMINAL_AUDIT = ROOT / (
    ".researchops/state/audits/"
    "radio_causality_two_board_hil_v2_terminal_audit_20260820.json"
)
BOUND_SHA256 = {
    "snapshot_receipt": "658df02451c3fb7b7f49658018b735c39d9159cc725059b27c1a01751730d20b",
    "terminal_audit": "4fdc0176ab72a3c3fe406ac6845b5f9fd576b677b0055f26ff6fc9e640ac14e6",
}
OUTPUT_SHA256 = {
    "primary": {
        "attempt.json": "8d0d12894a6647f08fda2657d998f1a5254d5b0273dc977edf69eb67fa8d6fcb",
        "flash_node_0.jlink": "431cd4050cd9ee39445bc1456fcf5f29c6ddd110381db48456c69ab071405945",
        "flash_node_0.json": "a82c0ed5e869459ee166d4ae0a430b70d913d265eaba181934c3ba00b2b3049b",
        "flash_node_1.jlink": "bc9d15c4ec50371d87a12e7534730ebdd2bb3b6282bf484c008d3164e6ae81bc",
        "flash_node_1.json": "184a9dda1eac1d46d98b2b8858942c0bb159e50a47291dd6b1cc0fcfd49b0ae7",
        "invocation.json": "4a5e2a1e7dec904b2a435d70a044808304c4ba818ae1a0334d54213ad9793da8",
        "result.json": "b399b7aba99f5d41d96e1dd4e9a8efee1b5763e6f8ec865b623c60fe5065e129",
        "serial.jsonl": "4061588c1ac91637ad17296df5360b0d57b90fee9a450a6acaf17d4531ea593f",
        "serial_epoch.json": "3c48a44b1cacfd885d44a502b84fc712f356814e446cdcc2bf628209537efe77",
        "start_node_0.jlink": "b81c23dfb8f4c1aa59d4327056d43daedaf9e105daa2ea38169d12154e61ba6b",
        "start_node_0.json": "782994773872a3da396a11c087b64038cce03063bb441e9c1687af50ab6c99bf",
        "start_node_1.jlink": "8c0cca14d407a001a83e8649406e8e66c66d989f9931891c1ee182416202985d",
        "start_node_1.json": "7a0d4c06f624ec1c53e38b49efdb3cb8c52031aeb67f7f4fa7f0525f811f71eb",
    },
    "replay": {
        "attempt.json": "25e88f846be7c9dcc1078054818297747ad4c80fbdc5b75099a1dd84eb48cbf7",
        "flash_node_0.jlink": "431cd4050cd9ee39445bc1456fcf5f29c6ddd110381db48456c69ab071405945",
        "flash_node_0.json": "02044a684b6e67c0d8b39bdba1de6c23af6d4e6b6b5e4c25617df60fa707cd06",
        "flash_node_1.jlink": "bc9d15c4ec50371d87a12e7534730ebdd2bb3b6282bf484c008d3164e6ae81bc",
        "flash_node_1.json": "a92d4aab783552d4f453279be148a9bf16573701ede8795ced027fcfd1518275",
        "invocation.json": "40cd3c14d0684e513b17a14f576a44a1321243c13ef7e70c235a3a77d2153a15",
        "result.json": "98ca657e5b96c9fad03a54fd5c40dde47d52d978c56952c3072ac274b6b584ce",
        "retained_primary_validation.json": "bc4571286c5c3eaece03ae272247733bb91bae90ca1992f8ae4d97449b69b72d",
        "serial.jsonl": "7b4d93eefd2604276267d52276ab5e77b5655cb54f2603598af2190115fd0c80",
        "serial_epoch.json": "6019db5e0b2a5816d73d7987a639fa96fd5dab5f2b52b4c16b49a573db1c92ed",
        "start_node_0.jlink": "1a150fb49a40c95649bad879ca5d62fa52a82f5dcf6166b7d3298b106a968695",
        "start_node_0.json": "796053677684d20cc058875d5131edd2b355aa5417cf7a45a7a09c120100a8e8",
        "start_node_1.jlink": "fafe3469022acf623ffb645c0191e3f8771e860b7dce41fcfe0904b71f5a89b7",
        "start_node_1.json": "52ccac7fbf914c97799e1cef06c053862517d0af62e01fa4b6719368bd2f35d7",
    },
}
TREE_SHA256 = {
    "primary": "5a5ec8e616397347b122eb24ed3ebb9e705ef3c8f8e9115f51c931c0e857c9b3",
    "replay": "e3412031167e031b6b67e16c873b326c17ec8831d280e4c2253f5cebabab9b12",
}


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant forbidden: {value}")


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_snapshot() -> Path:
    if _sha256(SNAPSHOT_RECEIPT) != BOUND_SHA256["snapshot_receipt"]:
        raise ValueError("source snapshot receipt mismatch")
    receipt = _json(SNAPSHOT_RECEIPT)
    members = receipt.get("members")
    if (
        receipt.get("contract_id") != CONTRACT_ID
        or receipt.get("member_count") != 95
        or not isinstance(members, list) or len(members) != 95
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


def _load_snapshot_modules(snapshot: Path):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(snapshot / "src"))
    from autorole.hardware import (  # pylint: disable=import-outside-toplevel
        radio_causality_hil as hil,
    )
    from autorole.hardware import (  # pylint: disable=import-outside-toplevel
        radio_causality_independent_preflight as preflight,
    )
    from autorole.hardware import (  # pylint: disable=import-outside-toplevel
        radio_causality_retained as retained,
    )
    from autorole.hardware import (  # pylint: disable=import-outside-toplevel
        radio_causality_schema as schema,
    )

    preflight.ROOT = ROOT
    return hil, retained, schema


def _validate_outputs() -> None:
    for mode, expected in OUTPUT_SHA256.items():
        output = EVIDENCE / mode
        if output.is_symlink() or not output.is_dir():
            raise ValueError(f"unsafe output directory: {mode}")
        if {path.name for path in output.iterdir()} != set(expected):
            raise ValueError(f"output roster mismatch: {mode}")
        rows = []
        for name, digest in sorted(expected.items()):
            path = output / name
            if path.is_symlink() or not path.is_file() or _sha256(path) != digest:
                raise ValueError(f"output identity mismatch: {mode}/{name}")
            rows.append(f"{digest}  {name}\n")
        if hashlib.sha256("".join(rows).encode()).hexdigest() != TREE_SHA256[mode]:
            raise ValueError(f"output tree mismatch: {mode}")


def _diagnose(mode: str, hil, schema) -> tuple[list[int], dict[str, object]]:
    records = []
    deltas: list[int] = []
    for record in schema.load_capture_jsonl(EVIDENCE / mode / "serial.jsonl"):
        if record.line.startswith("AR1 RADIO_CAUSAL_STIM_EVENT "):
            start = int(re.search(r" start_ms=(\d+)", record.line).group(1))
            finish = int(re.search(r" finish_ms=(\d+)", record.line).group(1))
            elapsed = int(re.search(r" elapsed_ms=(\d+)", record.line).group(1))
            outer = finish - start
            deltas.append(outer - elapsed)
            record = replace(
                record,
                line=re.sub(r" elapsed_ms=\d+", f" elapsed_ms={outer}", record.line),
            )
        records.append(record)
    return deltas, hil.validate_radio_causality_capture(records)


def validate_all() -> dict[str, object]:
    if _sha256(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ValueError("frozen contract mismatch")
    if _sha256(TERMINAL_AUDIT) != BOUND_SHA256["terminal_audit"]:
        raise ValueError("terminal audit mismatch")
    _validate_outputs()
    snapshot = _validate_snapshot()
    hil, retained, schema = _load_snapshot_modules(snapshot)
    contract = _json(CONTRACT_PATH)
    outputs = {
        mode: retained.validate_output(contract, mode, CONTRACT_SHA256)
        for mode in ("primary", "replay")
    }
    audit = _json(TERMINAL_AUDIT)
    diagnostics = {}
    for mode in ("primary", "replay"):
        deltas, result = _diagnose(mode, hil, schema)
        expected = audit["diagnostic_boundary_harmonization"][mode]
        for key, value in expected.items():
            observed_key = "decision" if key == "diagnostic_decision" else key
            if result.get(observed_key) != value:
                raise ValueError(f"diagnostic mismatch: {mode}/{key}")
        if deltas != audit[mode]["outer_minus_inner_elapsed_ms"]:
            raise ValueError(f"nested timing delta mismatch: {mode}")
        diagnostics[mode] = result
    if (
        any(row["decision"] != retained.FAIL_DECISION for row in outputs.values())
        or audit.get("terminal_decision") != retained.FAIL_DECISION
        or audit.get("primary_slot_consumed") is not True
        or audit.get("replay_slot_consumed") is not True
        or audit.get("third_run_allowed") is not False
        or audit.get("radio_causality_contract_pass_supported") is not False
    ):
        raise ValueError("terminal decision semantics mismatch")
    return {
        "schema": "autorole.radio-causality-two-board-hil.terminal-postrun.v2",
        "contract_id": CONTRACT_ID,
        "contract_sha256": CONTRACT_SHA256,
        "retained_outputs": outputs,
        "terminal_decision": retained.FAIL_DECISION,
        "root_cause": "nested_integer_millisecond_boundary_false_red",
        "diagnostic_boundary_harmonization": diagnostics,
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
