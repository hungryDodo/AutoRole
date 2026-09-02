from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_runtime_stage_accounting.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "runtime_stage_accounting_runner", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_stage_runner_dry_run_freezes_consumed_bounded_roster(capsys) -> None:
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["artifact_labels"] == list(module.ARTIFACT_LABELS)
    assert len(payload["artifact_labels"]) == 12
    assert payload["occupancy"] == 6
    assert payload["batches"] == [2, 4]
    assert payload["unique_builds"] == 24
    assert payload["flash_boots"] == 36
    assert payload["scored_steps_per_boot"] == 512
    assert payload["retained_whole_operator_cells"] == 24
    assert payload["writes_output"] is False
    assert payload["hardware"] is False
    assert payload["fresh_task_or_shape_outcomes_opened"] is False


def test_stage_runner_capture_order_brackets_every_label() -> None:
    module = _module()

    assert len(module.CAPTURE_ORDER) == 36
    grouped = {}
    for label, batch, replicate in module.CAPTURE_ORDER:
        grouped.setdefault(label, []).append((batch, replicate))
    assert list(grouped) == list(module.ARTIFACT_LABELS)
    assert all(
        rows == [(2, "a"), (4, "target"), (2, "b")]
        for rows in grouped.values()
    )


def test_stage_runner_materializes_all_existing_artifacts(tmp_path: Path) -> None:
    module = _module()

    artifacts = module.materialize_stage_artifacts(tmp_path)

    assert [row.spec.label for row in artifacts] == list(module.ARTIFACT_LABELS)
    assert [row.spec.message_operator for row in artifacts].count(
        "one_layer_relu_mean_sum"
    ) == 5
    assert [row.spec.message_operator for row in artifacts].count(
        "two_layer_relu_mean_max"
    ) == 7
    assert all(row.weights_header_sha256 for row in artifacts)
    trained = {row.spec.label: row for row in artifacts if row.spec.label.startswith("trained_")}
    assert trained["trained_current"].generated_dir == ROOT / "firmware/nrf52840/generated"


def test_stage_build_command_enables_only_profile_instrumentation(
    tmp_path: Path,
) -> None:
    module = _module()
    artifact = module.materialize_stage_artifacts(tmp_path)[1]

    command = module.stage_build_command(
        artifact=artifact, batch=4, build_root=tmp_path / "build"
    )

    assert "-DAUTOROLE_RUNTIME_PROFILE=1" in command
    assert "-DAUTOROLE_RUNTIME_STAGE_PROFILE=1" in command
    assert "-DAUTOROLE_PROFILE_NEIGHBORS=6" in command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=4" in command
    assert "-DAUTOROLE_PROFILE_SCORED_STEPS=512" in command
    assert "-DAUTOROLE_RUNTIME_PROFILE_ONE_LAYER_MAP_REDUCE=1" in command


def test_stage_runner_binds_exact_retained_24_cell_denominator() -> None:
    module = _module()
    frontier = module._safe_json(module.FRONTIER_PATH, module.FRONTIER_SHA256)
    schedule = module._safe_json(module.SCHEDULE_PATH, module.SCHEDULE_SHA256)
    prospective = module._safe_json(
        module.PROSPECTIVE_PATH, module.PROSPECTIVE_SHA256
    )

    rows = module.whole_operator_observations(
        frontier,
        schedule,
        prospective,
        frontier_sha256=module.FRONTIER_SHA256,
        schedule_sha256=module.SCHEDULE_SHA256,
        prospective_sha256=module.PROSPECTIVE_SHA256,
    )

    assert len(rows) == 24
    assert {(row.label, row.occupancy) for row in rows} == {
        (label, occupancy)
        for label in module.ARTIFACT_LABELS
        for occupancy in (4, 6)
    }


def test_stage_firmware_records_only_profile_guarded_stage_rows() -> None:
    source = (ROOT / "firmware/nrf52840/src/int8_nn.cpp").read_text(encoding="utf-8")
    profile = (ROOT / "firmware/nrf52840/src/runtime_stage_profile.cpp").read_text(
        encoding="utf-8"
    )
    header = (ROOT / "firmware/nrf52840/include/runtime_stage_profile.h").read_text(
        encoding="utf-8"
    )
    main = (ROOT / "firmware/nrf52840/runtime_profile/src/main.cpp").read_text(
        encoding="utf-8"
    )
    cmake = (ROOT / "firmware/nrf52840/runtime_profile/CMakeLists.txt").read_text(
        encoding="utf-8"
    )

    assert source.count("AUTOROLE_STAGE_RECORD") >= 8
    assert "#if AUTOROLE_RUNTIME_STAGE_PROFILE" in profile
    assert "autorole_runtime_stage_cycle_state" in profile
    assert "#define AUTOROLE_STAGE_RECORD(name, field)" in header
    assert "DWT->CYCCNT" in header
    assert "timing_counter_get" not in header
    assert "ARS BOOT schema=message_aware_runtime_stage_profile_v2" in main
    assert "counter=inline_dwt_cyccnt" in main
    assert "ARS DONE checksum=%08x" in main
    assert "AUTOROLE_RUNTIME_STAGE_PROFILE=${AUTOROLE_RUNTIME_STAGE_PROFILE}" in cmake
