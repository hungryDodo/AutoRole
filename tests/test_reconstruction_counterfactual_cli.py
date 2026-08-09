from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_counterfactual_cli_dry_run_is_seed_gated_and_write_free(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_reconstruction_counterfactual.py"),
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
    assert payload["seed"] == 7
    assert payload["held_out_test_consulted"] is False
    assert payload["algorithm"]["quadrature_points"] == 5
    assert payload["contract_sha256"] == (
        "995dc1f0f3c5a2d62f26d365e48212496aa9dba9ac9118d3cc1a0e8d6060fb94"
    )
    assert not output.exists()
    assert not output.with_suffix(".actor.pt").exists()
