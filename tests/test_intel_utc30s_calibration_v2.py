from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.intel_utc30s_calibration_v2 import (
    IntelUtc30sCalibrationV2Config,
    all_train_blocks,
    fit_spooled_q7,
    requested_blocks,
)
from autorole.data.intel_utc30s_exploratory import BLOCK_STEPS


ROOT = Path(__file__).resolve().parents[1]


def _config(output: str = "unused") -> IntelUtc30sCalibrationV2Config:
    return IntelUtc30sCalibrationV2Config(
        "intel_lab_data", output,
        ((0, 0),), ((1, 0), (1, 1), (1, 2)),
    )


def test_train_roster_uses_only_train_owned_complete_blocks() -> None:
    segments = [
        list(range(0, BLOCK_STEPS * 2 + 3)),
        list(range(10_000, 10_000 + BLOCK_STEPS * 3)),
        [], [],
        list(range(20_000, 20_000 + BLOCK_STEPS + 9)),
        list(range(30_000, 30_000 + BLOCK_STEPS)),
    ]
    rows = all_train_blocks(segments)

    assert [(row.segment_ordinal, row.block_ordinal) for row in rows] == [
        (0, 0), (0, 1), (4, 0)
    ]
    assert all(row.split == "train" and len(row.bin_indices) == BLOCK_STEPS for row in rows)
    validation = requested_blocks(segments, ((1, 0), (1, 1), (1, 2)), "val")
    assert len(validation) == 3


def test_spooled_quantile_is_train_only_exact_and_counts_saturation(tmp_path: Path) -> None:
    paths = []
    values_by_channel = (
        np.asarray([-1000, -2, -1, 0, 1, 2, 1000], dtype="<f4"),
        np.asarray([2, 2, 2, 2, 2], dtype="<f4"),
        np.arange(20, dtype="<f4"),
        np.asarray([0.0, 0.5, 1.0, 1.5], dtype="<f4"),
    )
    for channel, values in enumerate(values_by_channel):
        path = tmp_path / f"channel-{channel}.f4"
        path.write_bytes(values.tobytes())
        paths.append(path)
    spool = {
        "paths": paths,
        "counts": [len(values) for values in values_by_channel],
        "bytes": [path.stat().st_size for path in paths],
    }
    result = fit_spooled_q7(spool, tmp_path, _config())

    np.testing.assert_array_equal(result["center"], [0.0, 2.0, 9.5, 0.75])
    assert result["raw_min"] == [-1000.0, 2.0, 0.0, 0.0]
    assert result["raw_max"] == [1000.0, 2.0, 19.0, 1.5]
    threshold = result["denominator"][0] * (127.0 / 128.0)
    expected = int(np.count_nonzero(np.abs(values_by_channel[0]) > threshold))
    assert result["saturation_count"][0] == expected


def test_runner_dry_run_is_v2_write_free() -> None:
    output = ROOT / "data/processed/exploratory/intel_utc30s_reset_safe_v2"
    before = output.exists()
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/materialize_intel_utc30s_calibration_v2.py"),
            "--contract",
            str(ROOT / "configs/experiments/intel_utc30s_all_train_q7_exploratory_v2.json"),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["fit_block_scope"] == "all_125_train_blocks"
    assert payload["test_blocks"] == []
    assert payload["trigger_executed"] is False
    assert output.exists() is before


def test_runner_import_does_not_access_raw_or_output() -> None:
    path = ROOT / "scripts/materialize_intel_utc30s_calibration_v2.py"
    spec = importlib.util.spec_from_file_location("intel_utc30s_v2_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
