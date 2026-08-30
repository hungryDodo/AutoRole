#!/usr/bin/env python3
"""Read-only validation of both retained cadence-HIL failure attempts."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_ID = "autorole_runtime_cadence_one_board_hil_v1"
CONTRACT_PATH = ROOT / "configs/experiments/runtime_cadence_one_board_hil_v1.json"
FROZEN_RUNNER_PATH = ROOT / "scripts/hardware/run_runtime_cadence_one_board_hil_v1.py"
FROZEN_VALIDATOR_PATH = (
    ROOT / "scripts/hardware/validate_runtime_cadence_one_board_hil_v1.py"
)
EXPECTED_ERROR = (
    "ValueError: runtime cadence HIL evidence invalid: "
    "tick 1 sensor release/duration deadline exceeded"
)
FAIL_DECISION = "FAIL_STOP_RUNTIME_CADENCE_ONE_BOARD_HIL_V1"
NORMALIZED_TRACE_SHA256 = (
    "2c4cbf1b36cf1041e98234b1a22c79c388ee668780d985313abd15cb553f2f5c"
)
EXPECTED_BOUND_SHA256 = {
    "contract": "98bb79124a13aab3aef59ac240b59be72b6aa2b679cd328463495e09a576ea90",
    "runner": "7600cf672507b9457960ffedc3b5b7c92f08c8ea45904b121ffd334100a6b11d",
    "validator": "3957d34db452eac72450c1d235b6ad71b3801ec9b29f54fac80031e2bc3c6347",
}
RUN_PATHS = {
    "primary": (
        ROOT
        / ".researchops/state/experiments/"
        "runtime_cadence_one_board_hil_v1_2026-08-20/primary"
    ),
    "replay": (
        ROOT
        / ".researchops/state/experiments/"
        "runtime_cadence_one_board_hil_v1_2026-08-20/independent_replay_v1"
    ),
}
EXPECTED_RUN_SHA256 = {
    "primary": {
        "attempt_start.json": "7b9956ab833694ae822598905a46f50b179ead3b43385b60e6993d79d1ec4971",
        "flash.json": "29e88fb9a26e49107490d7b818d20ac985c2eabb1ad649db71ddbc306818c2a4",
        "flash_node_2.jlink": "5783a9be0f658378a49cc178afd240b42c88b43133c58b631e97daa808f4701e",
        "result.json": "fa3384eb43ad955dabd00e24d03824f6fc49e4746c05e6ba940562ac6e817d6b",
        "serial.jsonl": "0673e846eced0ecfa9b40f7c5cd21d68194c833bbb1a7f79c4dfdeeb5f0c4fe3",
    },
    "replay": {
        "attempt_start.json": "81e1b63c5f978cf226b9221fc45b226679619e4d24bd4b85adfc4265d21258e6",
        "flash.json": "33248dcd8d0a94eb2d076d03419d8d07bb96191861086bf801e94efcdea271ed",
        "flash_node_2.jlink": "5783a9be0f658378a49cc178afd240b42c88b43133c58b631e97daa808f4701e",
        "result.json": "bb5aadbe3693e3c507b53c3c3da71dd3d343d5eaa6419c9d42f4b5e4f809a5f6",
        "serial.jsonl": "0a12a2019aeae342f345673236310763117e4b41fbad93ae4c526013cfbf3a80",
    },
}
EXPECTED_FLASH_MODES = {
    "primary": "program_and_verify",
    "replay": "already_matched",
}
EXPECTED_NAMES = frozenset(next(iter(EXPECTED_RUN_SHA256.values())))
_TIMING_FIELD = re.compile(
    r" (?:planned_cycles|release_cycles|enqueue_cycles|dequeue_cycles|"
    r"finish_cycles|dispatch_enqueue_cycles|cycles)=[0-9]+"
)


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
            raise ValueError(f"duplicate retained JSON key: {key}")
        result[key] = value
    return result


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object
    )
    if not isinstance(value, dict):
        raise ValueError(f"retained JSON is not an object: {path}")
    return value


def _load_frozen_validator() -> ModuleType:
    for name, path in (
        ("contract", CONTRACT_PATH),
        ("runner", FROZEN_RUNNER_PATH),
        ("validator", FROZEN_VALIDATOR_PATH),
    ):
        if _sha256(path) != EXPECTED_BOUND_SHA256[name]:
            raise ValueError(f"frozen cadence HIL {name} raw identity mismatch")
    spec = importlib.util.spec_from_file_location(
        "runtime_cadence_one_board_hil_frozen_validator", FROZEN_VALIDATOR_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen cadence HIL validator")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    contract = _load_json(CONTRACT_PATH)
    receipt_row = contract.get("source_snapshot_receipt")
    if not isinstance(receipt_row, dict) or set(receipt_row) != {"path", "sha256"}:
        raise ValueError("frozen cadence source snapshot receipt row mismatch")
    receipt_path = ROOT / str(receipt_row["path"])
    if _sha256(receipt_path) != receipt_row["sha256"]:
        raise ValueError("frozen cadence source snapshot receipt identity mismatch")
    receipt = _load_json(receipt_path)
    entries = receipt.get("entries")
    if not isinstance(entries, list):
        raise ValueError("frozen cadence source snapshot entries are absent")
    snapshots: dict[Path, Path] = {}
    for row in entries:
        if not isinstance(row, dict) or set(row) != {
            "active_path", "snapshot_path", "sha256"
        }:
            raise ValueError("frozen cadence source snapshot row mismatch")
        active = (ROOT / str(row["active_path"])).resolve()
        snapshot = ROOT / str(row["snapshot_path"])
        if (
            snapshot.is_symlink()
            or not snapshot.is_file()
            or _sha256(snapshot) != row["sha256"]
            or active in snapshots
        ):
            raise ValueError("frozen cadence source snapshot member mismatch")
        snapshots[active] = snapshot

    original_sha256 = module._sha256

    def snapshot_aware_sha256(path: Path) -> str:
        snapshot = snapshots.get(path.resolve())
        return _sha256(snapshot) if snapshot is not None else original_sha256(path)

    module._sha256 = snapshot_aware_sha256

    def load_snapshot_module(name: str, active_relative: str) -> ModuleType:
        snapshot = snapshots.get((ROOT / active_relative).resolve())
        if snapshot is None:
            raise ValueError(f"frozen cadence snapshot omits {active_relative}")
        child_spec = importlib.util.spec_from_file_location(name, snapshot)
        if child_spec is None or child_spec.loader is None:
            raise RuntimeError(f"cannot load frozen cadence snapshot {active_relative}")
        child = importlib.util.module_from_spec(child_spec)
        sys.modules[name] = child
        child_spec.loader.exec_module(child)
        return child

    parser = load_snapshot_module(
        "runtime_cadence_one_board_hil_snapshot_parser",
        "src/autorole/hardware/runtime_cadence_hil.py",
    )
    evidence = load_snapshot_module(
        "runtime_cadence_one_board_hil_snapshot_evidence",
        "src/autorole/hardware/runtime_cadence_evidence.py",
    )
    module._parser = parser
    module.load_capture_jsonl = parser.load_capture_jsonl
    module.validate_cadence_capture = parser.validate_cadence_capture
    module.contract_firmware_sources = evidence.contract_firmware_sources
    module.validate_built_firmware_sources = evidence.validate_built_firmware_sources
    return module


def _validate_exact_output_roster(run_name: str, output: Path) -> None:
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"retained {run_name} output directory is unsafe")
    members = {path.name for path in output.iterdir()}
    if members != EXPECTED_NAMES:
        raise ValueError(f"retained {run_name} output roster mismatch")
    for name, expected in EXPECTED_RUN_SHA256[run_name].items():
        path = output / name
        if path.is_symlink() or not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"retained {run_name} {name} identity mismatch")


def _normalized_trace_sha256(records: Sequence[object]) -> str:
    lines: list[str] = []
    for record in records:
        line = getattr(record, "line", None)
        if not isinstance(line, str):
            raise ValueError("retained cadence record lacks a line")
        lines.append(_TIMING_FIELD.sub("", line))
    return hashlib.sha256("".join(f"{line}\n" for line in lines).encode()).hexdigest()


def _expected_line_order(records: Sequence[object]) -> None:
    lines = [getattr(record, "line", None) for record in records]
    if len(lines) != 200:
        raise ValueError(f"retained cadence capture line count mismatch: {len(lines)}")
    fixed_prefixes = (
        "*** Booting Zephyr OS build ",
        "AR1 BOOT node=2 ",
        "AR1 RELAY node=2 ready=0",
        "AR1 SENSOR source=deterministic_replay_v1 ",
        "AR1 CADENCE_CONTRACT ",
    )
    if any(not isinstance(lines[index], str) or not lines[index].startswith(prefix)
           for index, prefix in enumerate(fixed_prefixes)):
        raise ValueError("retained cadence preamble/order mismatch")
    offset = len(fixed_prefixes)
    for tick in range(64):
        for suffix in ("SENSOR", "INFER", "DISPATCH"):
            prefix = f"AR1 CADENCE_{suffix} node=2 tick={tick} "
            if not lines[offset].startswith(prefix):
                raise ValueError(f"retained cadence deferred ledger order mismatch at {tick}")
            offset += 1
    trailers = (
        "AR1 CADENCE_QUEUE node=2 ",
        "AR1 MEM node=2 ",
        "AR1 CADENCE_DONE node=2 ticks=64",
    )
    if any(not lines[offset + index].startswith(prefix)
           for index, prefix in enumerate(trailers)):
        raise ValueError("retained cadence trailer/order mismatch")


def _capture_metrics(frozen: ModuleType, capture_path: Path) -> dict[str, object]:
    parser = frozen._parser
    records = frozen.load_capture_jsonl(capture_path)
    _expected_line_order(records)
    groups, other = parser._group(records)
    contract_record, contract_fields = parser._one(
        groups[parser.CONTRACT_PREFIX], "CADENCE_CONTRACT"
    )
    queue_record, queue_fields = parser._one(
        groups[parser.QUEUE_PREFIX], "CADENCE_QUEUE"
    )
    done_record, done_fields = parser._one(
        groups[parser.DONE_PREFIX], "CADENCE_DONE"
    )
    profile_hz = parser._validate_contract(contract_fields)
    sensors = groups[parser.SENSOR_PREFIX]
    inferences = groups[parser.INFER_PREFIX]
    dispatches = groups[parser.DISPATCH_PREFIX]
    parser._validate_tick_rows(sensors, "sensor")
    parser._validate_tick_rows(inferences, "inference")
    parser._validate_tick_rows(dispatches, "dispatch")
    minimum_stack, mem_record = parser._validate_other(other, profile_hz)
    if parser._integer(done_fields, "ticks") != 64:
        raise ValueError("retained cadence completion count mismatch")
    if not (
        contract_record.monotonic_ns < sensors[0][0].monotonic_ns
        and dispatches[-1][0].monotonic_ns < queue_record.monotonic_ns
        < mem_record.monotonic_ns < done_record.monotonic_ns
        and done_record is records[-1]
    ):
        raise ValueError("retained cadence marker order mismatch")

    zero_queue_fields = (
        "sensor_put_failures", "sensor_purges", "sensor_second_put_failures",
        "dispatch_put_failures", "dispatch_purges",
        "dispatch_second_put_failures", "sensor_deadline_misses",
        "sensor_resyncs",
    )
    if any(parser._integer(queue_fields, key) != 0 for key in zero_queue_fields):
        raise ValueError("retained cadence queue counters are nonzero")
    if (
        parser._integer(queue_fields, "sensor_enqueues") != 64
        or parser._integer(queue_fields, "dispatch_enqueues") != 64
    ):
        raise ValueError("retained cadence enqueue counts mismatch")

    observed_error: str | None = None
    try:
        frozen.validate_cadence_capture(records)
    except ValueError as error:
        observed_error = f"{type(error).__name__}: {error}"
    if observed_error != EXPECTED_ERROR:
        raise ValueError(
            f"frozen cadence validator failure changed: {observed_error!r}"
        )

    first = sensors[0][1]
    second = sensors[1][1]
    last = sensors[-1][1]
    integer = parser._integer
    release0 = integer(first, "release_cycles")
    release1 = integer(second, "release_cycles")
    release_last = integer(last, "release_cycles")
    planned1 = integer(second, "planned_cycles")
    ledger_bytes = integer(queue_fields, "ledger_bytes")
    return {
        "record_count": len(records),
        "contract_markers": len(groups[parser.CONTRACT_PREFIX]),
        "sensor_rows": len(sensors),
        "inference_rows": len(inferences),
        "dispatch_rows": len(dispatches),
        "queue_markers": len(groups[parser.QUEUE_PREFIX]),
        "done_markers": len(groups[parser.DONE_PREFIX]),
        "profile_hz": profile_hz,
        "tick0_release_cycles": release0,
        "tick0_enqueue_cycles": integer(first, "enqueue_cycles"),
        "tick1_planned_cycles": planned1,
        "tick1_release_cycles": release1,
        "tick1_enqueue_cycles": integer(second, "enqueue_cycles"),
        "tick1_release_phase_ms_under_reported_profile_hz": (
            (planned1 - release1) * 1000.0 / profile_hz
        ),
        "tick0_to_tick1_elapsed_ms_under_reported_profile_hz": (
            (release1 - release0) * 1000.0 / profile_hz
        ),
        "tick0_to_tick63_elapsed_ms_under_reported_profile_hz": (
            (release_last - release0) * 1000.0 / profile_hz
        ),
        "expected_tick0_to_tick63_elapsed_ms": 6300.0,
        "ledger_bytes_observed": ledger_bytes,
        "ledger_bytes_frozen_expected": 3700,
        "minimum_stack_free_bytes": minimum_stack,
        "normalized_trace_sha256": _normalized_trace_sha256(records),
        "frozen_validator_error": observed_error,
        "first_capture_monotonic_ns": records[0].monotonic_ns,
        "last_capture_monotonic_ns": records[-1].monotonic_ns,
        "first_capture_wall_time_ns": records[0].wall_time_ns,
        "last_capture_wall_time_ns": records[-1].wall_time_ns,
    }


def _validate_run(
    frozen: ModuleType, contract: Mapping[str, Any], run_name: str
) -> dict[str, object]:
    output = RUN_PATHS[run_name]
    _validate_exact_output_roster(run_name, output)
    attempt = _load_json(output / "attempt_start.json")
    if (
        set(attempt)
        != {"schema", "contract_id", "contract_sha256", "run", "started_wall_time_ns"}
        or attempt.get("schema")
        != "autorole.runtime-cadence-one-board-hil.attempt.v1"
        or attempt.get("contract_id") != CONTRACT_ID
        or attempt.get("contract_sha256") != EXPECTED_BOUND_SHA256["contract"]
        or attempt.get("run") != run_name
        or type(attempt.get("started_wall_time_ns")) is not int
        or attempt["started_wall_time_ns"] <= 0
    ):
        raise ValueError(f"retained {run_name} attempt receipt mismatch")

    artifact_paths = frozen._validate_artifacts(contract)
    probe_serial = str(contract["hardware"]["probe_serial"])
    frozen._validate_flash(output, contract, artifact_paths["hex"], probe_serial)
    flash = _load_json(output / "flash.json")
    if flash.get("verification_mode") != EXPECTED_FLASH_MODES[run_name]:
        raise ValueError(f"retained {run_name} flash mode mismatch")

    capture_path = output / "serial.jsonl"
    metrics = _capture_metrics(frozen, capture_path)
    if (
        flash["started_wall_time_ns"] < attempt["started_wall_time_ns"]
        or flash["finished_wall_time_ns"] < flash["started_wall_time_ns"]
        or flash["finished_monotonic_ns"] < flash["started_monotonic_ns"]
        or metrics["first_capture_wall_time_ns"] < flash["finished_wall_time_ns"]
        or metrics["first_capture_monotonic_ns"] < flash["finished_monotonic_ns"]
    ):
        raise ValueError(f"retained {run_name} attempt/flash/capture order mismatch")

    result = _load_json(output / "result.json")
    if (
        set(result) != frozen._RESULT_KEYS
        or result.get("schema") != "autorole.runtime-cadence-one-board-hil.run.v1"
        or result.get("contract_id") != CONTRACT_ID
        or result.get("contract_sha256") != EXPECTED_BOUND_SHA256["contract"]
        or result.get("run") != run_name
        or result.get("decision") != FAIL_DECISION
        or result.get("artifact_hex_sha256") != contract["artifact"]["hex_sha256"]
        or result.get("capture_sha256") != EXPECTED_RUN_SHA256[run_name]["serial.jsonl"]
        or result.get("validation") is not None
        or result.get("error") != EXPECTED_ERROR
        or result.get("paper_eligible") is not False
    ):
        raise ValueError(f"retained {run_name} negative result mismatch")
    frozen._validate_inventory(result.get("inventory"), probe_serial)
    return {
        "output_path": output.relative_to(ROOT).as_posix(),
        "file_sha256": EXPECTED_RUN_SHA256[run_name],
        "flash_verification_mode": flash["verification_mode"],
        "decision": result["decision"],
        "paper_eligible": result["paper_eligible"],
        "capture": metrics,
    }


def validate_all() -> dict[str, object]:
    frozen = _load_frozen_validator()
    contract = frozen._load_contract()
    runs = {
        run_name: _validate_run(frozen, contract, run_name)
        for run_name in ("primary", "replay")
    }
    primary = runs["primary"]["capture"]
    replay = runs["replay"]["capture"]
    stable_keys = (
        "record_count", "contract_markers", "sensor_rows", "inference_rows",
        "dispatch_rows", "queue_markers", "done_markers", "profile_hz",
        "tick0_release_cycles", "tick0_enqueue_cycles", "tick1_planned_cycles",
        "tick1_release_cycles", "tick1_enqueue_cycles", "ledger_bytes_observed",
        "minimum_stack_free_bytes", "normalized_trace_sha256",
        "frozen_validator_error",
    )
    if any(primary[key] != replay[key] for key in stable_keys):
        raise ValueError("primary/replay cadence failure signature differs")
    if primary["normalized_trace_sha256"] != NORMALIZED_TRACE_SHA256:
        raise ValueError("primary/replay normalized cadence trace identity mismatch")
    return {
        "schema": "autorole.runtime-cadence-one-board-hil.failure-postrun.v2",
        "contract_id": CONTRACT_ID,
        "contract_sha256": EXPECTED_BOUND_SHA256["contract"],
        "frozen_runner_sha256": EXPECTED_BOUND_SHA256["runner"],
        "frozen_validator_sha256": EXPECTED_BOUND_SHA256["validator"],
        "runs": runs,
        "replay_relation": {
            "raw_capture_byte_equal": False,
            "normalized_non_timing_trace_byte_equal": True,
            "normalized_trace_sha256": NORMALIZED_TRACE_SHA256,
            "exact_tick0_tick1_failure_witness_equal": True,
            "exact_frozen_validator_error_equal": True,
        },
        "terminal_decision": FAIL_DECISION,
        "third_run_allowed": False,
        "hardware_mutated_by_validator": False,
        "claim_boundary": {
            "physical_program_and_verify_supported": True,
            "complete_physical_capture_supported": True,
            "runtime_cadence_gate_supported": False,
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
