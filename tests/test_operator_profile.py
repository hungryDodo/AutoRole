from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from autorole.models.operator_profile import (
    OperatorCase,
    int8_live_bytes,
    operator_macs,
    profile_operator,
)
from autorole.models.registry import BlockSpec


ROOT = Path(__file__).resolve().parents[1]


def test_operator_accounting_distinguishes_dense_depthwise_and_recurrent() -> None:
    conv = OperatorCase("conv", BlockSpec("conv1d", 8, 16, kernel_size=3), sequence_length=10)
    depthwise = OperatorCase(
        "dw", BlockSpec("depthwise_conv1d", 8, 16, kernel_size=3), sequence_length=10
    )
    recurrent = OperatorCase("gru", BlockSpec("recurrent", 8, 16))

    assert operator_macs(conv) == 10 * 8 * 16 * 3
    assert operator_macs(depthwise) == 10 * (8 * 3 + 8 * 16)
    assert operator_macs(depthwise) < operator_macs(conv)
    assert operator_macs(recurrent) == 3 * (8 * 16 + 16 * 16)
    assert int8_live_bytes(depthwise) == 8 * 10 + 16 * 10


def test_depthwise_live_bytes_include_intermediate_for_narrow_projection() -> None:
    depthwise = OperatorCase(
        "dw_narrow",
        BlockSpec("depthwise_conv1d", 16, 4, kernel_size=3),
        sequence_length=10,
    )

    # input + depthwise intermediate is the peak; input + final output is not.
    assert int8_live_bytes(depthwise) == 2 * 16 * 10


def test_cpu_profile_reports_actual_shapes_and_host_only_scope() -> None:
    case = OperatorCase(
        "mlp", BlockSpec("mlp", 4, 4, hidden_dim=6, depth=2), batch_size=2
    )

    result = profile_operator(case, device="cpu", warmup=0, repeats=2)

    assert result["parameters"] == 4 * 6 + 6 + 6 * 4 + 4
    assert result["output_shape"] == [2, 4]
    assert result["median_batch_us"] > 0
    assert result["claim_scope"].startswith("host_fp32_operator_screen")


def test_operator_profile_cli_dry_run_does_not_write(tmp_path: Path) -> None:
    output = tmp_path / "profile.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/export/profile_operators.py"),
        "--widths",
        "8",
        "--out",
        str(output),
        "--dry-run",
    ]

    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)

    assert payload["dry_run"] is True
    assert len(payload["profiles"]) == 8
    assert not output.exists()
