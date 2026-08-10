from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import subprocess
import sys

from autorole.hardware.ppk2_marker_diagnostic import diagnose_marker_probe_words


ROOT = Path(__file__).resolve().parents[1]


def _words(digital: list[int]) -> np.ndarray:
    return np.asarray(
        [10 | (1 << 14) | ((index % 64) << 18) | (bits << 24)
         for index, bits in enumerate(digital)],
        dtype=np.uint32,
    )


def test_all_trace_d0_high_is_not_relabelled_as_wiring_error() -> None:
    result = diagnose_marker_probe_words(_words([1] * 600))

    assert result.classification == "gate_open_before_capture_or_d0_held_high"
    assert result.wiring_error_proven is False
    assert result.retry_long_capture is False


def test_complete_preamble_and_open_gate_is_valid_probe() -> None:
    digital = [0] * 20
    for _ in range(4):
        digital.extend([1 << 7] * 100)
        digital.extend([0] * 100)
    digital.extend([1] * 500)

    result = diagnose_marker_probe_words(_words(digital))

    assert result.classification == "valid_probe"
    assert result.marker_valid is True
    assert result.retry_long_capture is True


def test_all_digital_low_does_not_prove_a_wiring_fault() -> None:
    result = diagnose_marker_probe_words(_words([0] * 600))

    assert result.classification == "marker_firmware_or_digital_activity_not_observed"
    assert result.wiring_error_proven is False
    assert result.retry_long_capture is False


def test_probe_cli_reports_agent_diagnosis_without_claiming_wiring(tmp_path: Path) -> None:
    raw = tmp_path / "samples.raw32le"
    raw.write_bytes(_words([1] * 600).astype("<u4").tobytes())

    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hardware/ppk2.py"),
            "verify",
            str(raw),
            "--require-probe-markers",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert process.returncode == 3
    payload = json.loads(process.stdout)
    assert payload["diagnosis"]["classification"] == (
        "gate_open_before_capture_or_d0_held_high"
    )
    assert payload["diagnosis"]["wiring_error_proven"] is False
