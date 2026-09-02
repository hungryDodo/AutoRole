from __future__ import annotations

import json
import subprocess


def test_p1_cli_dry_run_is_non_writing_and_non_experimental() -> None:
    result = subprocess.run(
        [".venv/bin/python", "scripts/data/run_p1_data_semantics.py", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["ready"] is True
    assert payload["writes_output"] is False
    assert payload["training"] is False
    assert payload["hardware"] is False
    assert payload["datasets"] == 11
