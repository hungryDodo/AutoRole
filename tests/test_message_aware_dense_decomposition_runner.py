from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/run_message_aware_dense_decomposition.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "runtime_dense_decomposition_runner", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dense_runner_dry_run_freezes_bounded_consumed_roster(capsys) -> None:
    module = _module()

    assert module.main(["--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert len(payload["primitive_labels"]) == 10
    assert payload["batches"] == [2, 4]
    assert payload["whole_operator_cells"] == 24
    assert payload["unique_builds"] == 20
    assert payload["flash_boots"] == 30
    assert payload["fresh_task_or_shape_outcomes_opened"] is False
    assert payload["writes_output"] is False
    assert payload["hardware"] is False


def test_dense_runner_capture_order_brackets_each_primitive() -> None:
    module = _module()

    assert len(module.CAPTURE_ORDER) == 30
    for label in module.CAPTURE_ORDER[::3]:
        assert label[1:] == (2, "a")
    grouped = {}
    for label, batch, replicate in module.CAPTURE_ORDER:
        grouped.setdefault(label, []).append((batch, replicate))
    assert len(grouped) == 10
    assert all(
        rows == [(2, "a"), (4, "target"), (2, "b")]
        for rows in grouped.values()
    )


def test_dense_runner_materializes_exact_shape_layer_pairs(tmp_path: Path) -> None:
    module = _module()

    artifacts = module.materialize_primitive_artifacts(tmp_path)

    assert len(artifacts) == 10
    assert [row.spec.layer_index for row in artifacts] == [0, 2] * 5
    assert [row.spec.input_dim for row in artifacts] == [
        8,
        8,
        12,
        16,
        20,
        32,
        10,
        12,
        16,
        24,
    ]
    assert all(row.weights_header_sha256 for row in artifacts)


def test_dense_build_command_binds_layer_shape_and_schedule(tmp_path: Path) -> None:
    module = _module()
    artifact = module.materialize_primitive_artifacts(tmp_path)[3]

    command = module.dense_build_command(
        artifact=artifact, batch=4, build_root=tmp_path / "build"
    )

    assert "-DAUTOROLE_DENSE_PROFILE=1" in command
    assert "-DAUTOROLE_DENSE_PROFILE_LAYER=2" in command
    assert "-DAUTOROLE_CMSIS_MESSAGE_BATCH=4" in command
    assert f"-DAUTOROLE_PROFILE_ARTIFACT_LABEL={artifact.spec.label}" in command


def test_dense_runner_loads_exact_24_consumed_comparisons() -> None:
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
    mid24 = next(
        row for row in rows if row.label == "2layer_mid24" and row.occupancy == 4
    )
    assert mid24.median_saved_cycles == 781
    assert mid24.primitive_labels == ("dense_mid24_l0", "dense_mid24_l2")


def test_dense_profile_firmware_is_no_rf_and_keeps_equal_four_row_work() -> None:
    source = (ROOT / "firmware/nrf52840/dense_profile/src/main.cpp").read_text(
        encoding="utf-8"
    )
    config = (ROOT / "firmware/nrf52840/dense_profile/prj.conf").read_text(
        encoding="utf-8"
    )

    assert "constexpr int kRows = 4;" in source
    assert source.count("autorole_dense_q7_rows") == 3
    assert "CONFIG_BT=n" in config
    assert "CONFIG_GPIO=n" in config


def test_dense_openocd_flash_command_binds_image_and_probe(tmp_path: Path) -> None:
    module = _module()
    image = tmp_path / "zephyr.hex"
    openocd = tmp_path / "openocd"
    image.write_bytes(b":020000040000FA\n")
    (openocd / "bin").mkdir(parents=True)
    (openocd / "bin/openocd").write_bytes(b"binary")
    (openocd / "openocd/scripts").mkdir(parents=True)

    command = module.openocd_flash_command(
        hex_path=image,
        openocd_root=openocd,
        probe_serial="001050247589",
    )

    assert command[0] == str(openocd / "bin/openocd")
    assert "adapter serial 001050247589" in command
    assert f"program {image.resolve()} verify reset exit" in command[-1]
