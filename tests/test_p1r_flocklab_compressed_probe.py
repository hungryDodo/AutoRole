from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace, JULY_OCTOBER_COMMON_NODE_IDS
from autorole.data.p1r_flocklab_compressed_probe import (
    _fit_ridge,
    _predict,
    _probe_counts,
    _sample_observed,
    _smooth,
    load_compressed_probe_config,
)
from autorole.data.p1r_flocklab_persistent_probe import (
    _work_row,
    load_persistent_probe_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_chronological_compressed_probe.yaml"
BASE = ROOT / "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_compressed_probe.py"


def _trace(prr: np.ndarray, month: str = "fixture") -> FlockLabSkyTrace:
    return FlockLabSkyTrace(
        timestamps=tuple(f"t{index}" for index in range(len(prr))),
        test_ids=tuple(1000 + index for index in range(len(prr))),
        node_ids=JULY_OCTOBER_COMMON_NODE_IDS,
        prr=np.asarray(prr, dtype=float),
        audit={"month": month},
    )


def test_config_freezes_chronology_information_and_work(tmp_path: Path) -> None:
    config = load_compressed_probe_config(CONFIG)
    assert config.fit_months == (("2019-07", 223), ("2019-10", 130))
    assert config.selection_month == ("2019-11", 108)
    assert config.validation_month == ("2019-12", 100)
    assert config.subset_size == 6
    assert config.probes_per_test == 32
    assert config.total_transmissions == 3264

    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace("subset_size: 6", "subset_size: 5"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bounded model family"):
        load_compressed_probe_config(changed)


def test_ridge_link_model_reconstructs_a_low_rank_fixture() -> None:
    axis = np.linspace(0.1, 0.9, 20)
    values = np.column_stack((axis, 1.0 - axis, 0.25 + 0.5 * axis, axis * 0.75))
    model = _fit_ridge(values, (0, 1), 0.001)
    prediction = _predict(model, values[:, (0, 1)])
    assert prediction.shape == values.shape
    assert float(np.sqrt(np.mean((prediction - values) ** 2))) < 1e-4


def test_paid_projection_cannot_see_current_unprobed_links() -> None:
    node_count = len(JULY_OCTOBER_COMMON_NODE_IDS)
    left = np.full((3, node_count, node_count), 0.5)
    right = left.copy()
    sink = JULY_OCTOBER_COMMON_NODE_IDS.index(10)
    relay_positions = tuple(
        JULY_OCTOBER_COMMON_NODE_IDS.index(node) for node in (1, 2, 3, 11, 15, 20, 23, 25, 26, 32)
    )
    subset = (0, 2, 4, 6, 7, 9)
    unprobed = relay_positions[1]
    right[:, unprobed, sink] = 1.0
    got_left = _sample_observed(
        _trace(left), relay_positions, subset, seed=9203, total_probes=32,
        posterior="jeffreys",
    )
    got_right = _sample_observed(
        _trace(right), relay_positions, subset, seed=9203, total_probes=32,
        posterior="jeffreys",
    )
    np.testing.assert_array_equal(got_left, got_right)

    probed = relay_positions[subset[0]]
    changed_matrix = right.copy()
    changed_matrix[:, probed, sink] = 1.0
    changed = _sample_observed(
        _trace(changed_matrix), relay_positions, subset, seed=9203, total_probes=32,
        posterior="jeffreys",
    )
    assert not np.array_equal(got_left, changed)


def test_smoothing_is_causal_and_resets_per_trace() -> None:
    values = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    got = _smooth(values, 0.5)
    np.testing.assert_allclose(got[0], values[0])
    np.testing.assert_allclose(got[1], [0.5, 0.5])
    changed = values.copy()
    changed[2] = [1.0, 1.0]
    np.testing.assert_allclose(_smooth(changed, 0.5)[:2], got[:2])


def test_probe_allocation_and_candidate_work_close_exactly() -> None:
    assert _probe_counts(6, 32) == (6, 6, 5, 5, 5, 5)
    base = load_persistent_probe_config(BASE)
    work = _work_row(16, 32, 99, base)
    assert work == {
        "task_packet_link_attempts": 3168,
        "block_ack_link_transmissions": 32,
        "route_command_link_transmissions": 32,
        "probe_link_transmissions": 32,
        "dummy_link_transmissions": 0,
        "total_modeled_link_transmissions": 3264,
    }


def test_runner_dry_run_is_write_free() -> None:
    config = load_compressed_probe_config(CONFIG)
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
    assert payload["writes_output"] is False
    assert payload["fresh_data"] is False
    assert payload["hardware"] is False
    after = output.read_bytes() if output.exists() else None
    assert after == before
