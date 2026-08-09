from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_soft_ranking_cli_dry_run_is_write_free(tmp_path: Path) -> None:
    output = tmp_path / "soft.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/probe_reconstruction_soft_ranking.py"),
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
    assert payload["pair_count"] == 80
    assert payload["held_out_test_consulted"] is False
    assert not output.exists()
