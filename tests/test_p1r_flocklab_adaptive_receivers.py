from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_adaptive_receivers_config import (
    load_adaptive_receiver_config,
)
from autorole.data.p1r_flocklab_adaptive_receivers_mechanisms import (
    activation_plan,
    block_source_mask,
    ranked_block_mask,
    roll_activation,
    roll_selective_retry,
    temporal_rotation_mask,
)
from autorole.data.p1r_flocklab_opportunistic_mechanisms import PriorityPlan


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_native_adaptive_receiver_set_pilot.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_adaptive_receivers.py"


def _trace(*, both_receive: bool = False, suppression_heard: bool = True) -> FlockLabPacketTrace:
    streams = np.zeros((1, 4, 4, 100), dtype=np.uint8)
    for node in range(4):
        streams[:, node, node, :] = 1
    streams[:, 0, 2, 32:] = 1
    streams[:, 2, 3, 32:] = 1
    if both_receive:
        streams[:, 0, 1, 32:] = 1
        streams[:, 1, 3, 32:] = 1
        streams[:, 1, 2, 32:] = int(suppression_heard)
    return FlockLabPacketTrace(
        (7,), (10, 11, 12, 13), streams, {"month": "synthetic"},
    )


def _plans() -> tuple[PriorityPlan, PriorityPlan]:
    probes = np.zeros((1, 1), dtype=np.int32)
    primary = PriorityPlan(
        "k1", np.asarray([[[[1]]]], dtype=np.int16), 32,
        probes.copy(), True, True, "test",
    )
    expanded = PriorityPlan(
        "k2", np.asarray([[[[1, 2]]]], dtype=np.int16), 32,
        probes.copy(), True, True, "test",
    )
    return primary, expanded


def test_config_freezes_parallel_families_and_consumed_boundary(tmp_path: Path) -> None:
    config = load_adaptive_receiver_config(CONFIG)
    assert config.budgets == (0, 4, 5, 6, 8, 16)
    assert config.primary_budget == 6
    assert config.minimum_adaptive_improvement == 0.05
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "december_outcomes_already_inspected: true",
            "december_outcomes_already_inspected: false",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="information boundary"):
        load_adaptive_receiver_config(changed)


def test_block_and_ranked_masks_hold_exact_backup_budget() -> None:
    block = block_source_mask((2, 3, 4), (1, 3))
    assert block.shape == (2, 3, 4, 68)
    assert np.all(block.sum(axis=(2, 3)) == 136)
    scores = np.asarray([[[0.1, 0.4, 0.3, 0.2]]], dtype=float)
    ranked = ranked_block_mask(scores, 2)
    assert np.flatnonzero(ranked[0, 0, :, 0]).tolist() == [1, 2]
    assert np.all(ranked[0, 0].sum(axis=1) == [0, 68, 68, 0])


def test_temporal_rotation_matches_budget_without_source_specialization() -> None:
    mask = temporal_rotation_mask((2, 3, 4), 2)
    assert np.all(mask.sum(axis=2) == 2)
    assert np.all(mask.sum(axis=(2, 3)) == 136)
    assert np.all(mask.sum(axis=(0, 1, 3)) == 204)


def test_backup_activation_recovers_local_reception_with_exact_listening() -> None:
    primary, expanded = _plans()
    off = activation_plan(
        "off", primary, expanded, block_source_mask((1, 1, 1), ()),
        causal=True, selectable=True, boundary="test",
    )
    on = activation_plan(
        "on", primary, expanded, block_source_mask((1, 1, 1), (0,)),
        causal=True, selectable=True, boundary="test",
    )
    reference = roll_activation(_trace(), off, (0,), 3, (0,))
    candidate = roll_activation(_trace(), on, (0,), 3, (0,))
    assert reference.mean_loss == 1
    assert candidate.mean_loss == 0
    assert candidate.mean_work()["primary_listen_windows"] == 68
    assert candidate.mean_work()["backup_listen_windows"] == 68
    assert candidate.mean_work()["realized_source_tx"] == 68
    assert candidate.mean_work()["realized_relay_tx"] == 68


def test_native_suppression_hearing_retains_failed_cancellation_work() -> None:
    primary, expanded = _plans()
    plan = activation_plan(
        "on", primary, expanded, block_source_mask((1, 1, 1), (0,)),
        causal=True, selectable=True, boundary="test",
    )
    heard = roll_activation(
        _trace(both_receive=True, suppression_heard=True), plan, (0,), 3, (0,),
        suppression="native_link_hearing",
    )
    missed = roll_activation(
        _trace(both_receive=True, suppression_heard=False), plan, (0,), 3, (0,),
        suppression="native_link_hearing",
    )
    assert heard.mean_work()["realized_relay_tx"] == 68
    assert missed.mean_work()["realized_relay_tx"] == 136
    assert missed.mean_work()["suppression_miss_packets"] == 68
    assert missed.mean_work()["duplicate_sink_rx"] == 68
    assert missed.selectable is False


def test_selective_retry_charges_capacity_and_realized_attempts() -> None:
    primary, _ = _plans()
    streams = _trace(both_receive=True).streams.copy()
    streams[:, 0, 1, 32::2] = 0
    trace = FlockLabPacketTrace(
        (7,), (10, 11, 12, 13), streams, {"month": "synthetic"},
    )
    arm = roll_selective_retry("retry", trace, primary, (0,), 3, (0,), (0,))
    work = arm.mean_work()
    assert work["requested_source_tx_capacity"] == 136
    assert 68 < work["realized_source_tx"] <= 136
    assert work["primary_listen_windows"] == work["realized_source_tx"]
    assert work["backup_listen_windows"] == 0


def test_runner_dry_run_is_explicit_and_write_free() -> None:
    config = load_adaptive_receiver_config(CONFIG)
    output = ROOT / config.output_json
    before = output.read_bytes() if output.exists() else None
    environment = dict(os.environ)
    environment.update({
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    })
    completed = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(RUNNER), "--dry-run"],
        cwd=ROOT, env=environment, check=True, capture_output=True, text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["backup_source_budgets"] == [0, 4, 5, 6, 8, 16]
    assert payload["primary_budget"] == 6
    assert payload["writes_output"] is payload["fresh_data"] is False
    assert payload["learner"] is payload["simulator"] is payload["hardware"] is False
    assert (output.read_bytes() if output.exists() else None) == before


def test_adaptive_receiver_files_stay_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/p1r_flocklab_adaptive_receivers_config.py",
        ROOT / "src/autorole/data/p1r_flocklab_adaptive_receivers_mechanisms.py",
        ROOT / "src/autorole/data/p1r_flocklab_adaptive_receivers.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
