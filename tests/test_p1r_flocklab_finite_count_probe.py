from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from autorole.data.p1r_flocklab_finite_count_probe import load_finite_count_probe_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_finite_count_aware_compressed_probe.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_finite_count_probe.py"


def test_finite_count_config_freezes_bounded_search_and_month_cut(tmp_path: Path) -> None:
    config = load_finite_count_probe_config(CONFIG)
    assert config.subset_sizes == (3, 4, 5, 6)
    assert config.ridge_candidates == (0.001, 0.1, 10.0)
    assert config.retain_per_size == 5
    assert config.selection_month == ("2019-11", 108)
    assert config.validation_month == ("2019-12", 100)
    assert config.probes_per_test == 32
    assert config.total_transmissions == 3264

    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "subset_size_candidates: [3, 4, 5, 6]",
            "subset_size_candidates: [2, 3, 4, 5, 6]",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bounded search"):
        load_finite_count_probe_config(changed)


def test_finite_count_runner_dry_run_is_write_free() -> None:
    config = load_finite_count_probe_config(CONFIG)
    output = ROOT / config.output_json
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(RUNNER), "--dry-run"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["prescreened_models"] == 20
    assert payload["writes_output"] is False
    assert payload["fresh_data"] is False
    assert payload["hardware"] is False
    after = output.read_bytes() if output.exists() else None
    assert after == before
