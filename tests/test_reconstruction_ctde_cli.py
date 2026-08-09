from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_reconstruction_ctde_cli_dry_run_is_write_free(tmp_path: Path) -> None:
    output = tmp_path / "result.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/train_reconstruction_ctde.py"),
            "--seed",
            "23",
            "--resource-coefficient",
            "0.15",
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
    assert payload["checkpoint_sha256"] == "8109d0469fc97341ed89e8f636f58f82e843a0d2a2aa78803591a8ef9244c74e"
    assert payload["energy_profile"]["paper_eligible"] is False
    assert not output.exists()
    assert not output.with_suffix(".actor.pt").exists()
