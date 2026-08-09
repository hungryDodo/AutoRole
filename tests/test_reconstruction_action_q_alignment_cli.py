from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_action_q_alignment_cli_dry_run_is_lineage_bound_and_write_free(
    tmp_path: Path,
) -> None:
    output = tmp_path / "alignment.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/align_reconstruction_action_q.py"),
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
    assert payload["coordinate_count"] == 10
    assert payload["held_out_test_consulted"] is False
    assert payload["counterfactual_result_sha256"] == (
        "6dafdef4d6ae6729dc1b919a831b775e46dd099ba9365baf3f3250067b8435e0"
    )
    assert not output.exists()
