from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_reconstruction_credit_probe_cli_dry_run_is_write_free(tmp_path: Path) -> None:
    output = tmp_path / "credit-probe.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/probe_reconstruction_credit.py"),
            "--device",
            "cpu",
            "--out",
            str(output),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(completed.stdout)
    assert payload["dry_run"] is True
    assert payload["held_out_test_consulted"] is False
    assert payload["contract_sha256"] == (
        "dbac43c59394fca9bec6a2114df3d61c7916b6db61183d0b81b77c4715fb11fe"
    )
    assert payload["coordinate_count"] == 16 * 5
    assert payload["repeat_count"] == 2
    assert not output.exists()
