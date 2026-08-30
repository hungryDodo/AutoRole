from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.intel_utc30s_exploratory import (
    BLOCK_STEPS,
    IntelUtc30sConfig,
    build_structural_index,
    decode_blocks,
    fit_train_q7,
    quantize_payload,
    select_blocks,
)


ROOT = Path(__file__).resolve().parents[1]


def _config(output: str = "unused") -> IntelUtc30sConfig:
    return IntelUtc30sConfig(
        "intel_lab_data", output,
        ((0, 0),), ((1, 0), (1, 1), (1, 2)), 99.0, 120,
    )


def _source(path: Path) -> None:
    origin = datetime(2004, 1, 1, tzinfo=timezone.utc)
    rows = []
    epoch = 0
    for segment, first_bin in enumerate((0, 600)):
        length = BLOCK_STEPS if segment == 0 else BLOCK_STEPS * 3
        for step in range(length):
            timestamp = origin + timedelta(seconds=(first_bin + step) * 30 + 15)
            humidity = "nan" if segment == 1 and step == 1 else str(30 + step % 3)
            rows.append(
                f"{timestamp:%Y-%m-%d %H:%M:%S} {epoch} 1 20 {humidity} 40 2.5\n"
            )
            epoch += 1
    path.write_text("".join(rows), encoding="ascii")


def test_grid_blocks_are_contiguous_reset_safe_and_nonfinite_is_missing(tmp_path: Path) -> None:
    source = tmp_path / "data.txt"
    _source(source)
    index = build_structural_index(source, tmp_path)
    blocks = select_blocks(index["segments"], _config())

    assert [len(row.bin_indices) for row in blocks["train"] + blocks["val"]] == [
        BLOCK_STEPS, BLOCK_STEPS, BLOCK_STEPS, BLOCK_STEPS
    ]
    decoded = decode_blocks(
        source, index["offsets"], index["minimum_bin"], blocks["val"]
    )
    assert decoded["mask"].shape == (3, BLOCK_STEPS, 54, 4)
    assert not decoded["mask"][0, 1, 0, 1]
    assert np.all(np.diff(decoded["timestamps_us"], axis=1) == 30_000_000)


def test_Q7_fit_uses_only_supplied_train_values_and_saturates_extremes() -> None:
    values = np.zeros((1, 4, 2, 4), np.float32)
    mask = np.ones_like(values, dtype=bool)
    values[..., 0] = np.arange(8).reshape(1, 4, 2)
    values[..., 1:] = 2.0
    center, denominator = fit_train_q7(values, mask, _config())
    validation = values.copy()
    validation[..., 0] = 1e9
    result = quantize_payload(validation, mask, center, denominator)

    assert center[0] == 3.5
    assert np.all(result["q7"][..., 0] == 127)
    assert result["saturation"][0] == 1.0


def test_runner_dry_run_is_write_free(tmp_path: Path) -> None:
    output = ROOT / "data/processed/exploratory/intel_utc30s_reset_safe_v1"
    before = output.exists()
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/materialize_intel_utc30s_exploratory.py"),
            "--contract",
            str(ROOT / "configs/experiments/intel_utc30s_reset_safe_exploratory_v1.json"),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["test_blocks"] == []
    assert payload["test_payload_values_parsed"] is False
    assert output.exists() is before


def test_runner_import_has_no_materialization_side_effect() -> None:
    path = ROOT / "scripts/materialize_intel_utc30s_exploratory.py"
    spec = importlib.util.spec_from_file_location("intel_utc30s_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
