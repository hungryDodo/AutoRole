from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_opportunistic_config import (
    load_opportunistic_pilot_config,
)
from autorole.data.p1r_flocklab_opportunistic_mechanisms import (
    PriorityPlan,
    anchored_fallback_plan,
    priority_plans,
    roll_forwarding,
    roll_static_retry,
    rotate_receiver_suffixes,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_native_opportunistic_forwarding_pilot.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_opportunistic.py"


def _trace(*, both_receive: bool = False) -> FlockLabPacketTrace:
    streams = np.zeros((1, 4, 4, 100), dtype=np.uint8)
    for node in range(4):
        streams[:, node, node, :] = 1
    streams[:, 0, 2, 32:] = 1
    streams[:, 2, 3, 32:] = 1
    if both_receive:
        streams[:, 0, 1, 32:] = 1
        streams[:, 1, 3, 32:] = 1
    return FlockLabPacketTrace(
        (7,), (10, 11, 12, 13), streams, {"month": "synthetic"},
    )


def _plan(size: int) -> PriorityPlan:
    order = np.asarray([[[[1, 2][:size]]]], dtype=np.int16)
    return PriorityPlan(
        f"plan_k{size}", order, 32, np.zeros((1, 1), dtype=np.int32),
        True, True, "test",
    )


def test_config_freezes_consumed_and_counterfactual_boundaries(tmp_path: Path) -> None:
    config = load_opportunistic_pilot_config(CONFIG)
    assert config.primary_candidate == "selected_two_stage_32_receiver_priority_k2"
    assert config.reference == "selected_two_stage_32_receiver_priority_k1"
    assert config.alignment_offsets == (0, 5, 10, 15, 20, 25)
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "december_was_inspected_during_engineering_screen: true",
            "december_was_inspected_during_engineering_screen: false",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="boundary"):
        load_opportunistic_pilot_config(changed)


def test_receiver_driven_fallback_uses_current_local_reception() -> None:
    trace = _trace()
    candidate = roll_forwarding(
        "candidate", trace, _plan(2), (0,), 3, (0,), mode="priority",
    )
    reference = roll_forwarding(
        "reference", trace, _plan(1), (0,), 3, (0,), mode="priority",
    )
    dummy = roll_forwarding(
        "dummy", trace, _plan(2), (0,), 3, (0,), mode="dummy",
    )
    assert candidate.mean_loss == 0
    assert reference.mean_loss == dummy.mean_loss == 1
    candidate_work = candidate.work_totals()
    dummy_work = dummy.work_totals()
    assert candidate_work["realized_source_tx"] == 68
    assert candidate_work["realized_relay_tx"] == 68
    assert candidate_work["candidate_listen_windows"] == 136
    assert dummy_work["candidate_listen_windows"] == 136
    assert dummy_work["realized_relay_tx"] == 0


def test_anchored_fallback_preserves_k1_choice_before_adding_backup() -> None:
    primary = PriorityPlan(
        "k1", np.asarray([[[[2]]]], dtype=np.int16), 32,
        np.zeros((1, 1), dtype=np.int32), True, True, "test",
    )
    anchored = anchored_fallback_plan("anchored", primary, _plan(2))
    assert anchored.orders.tolist() == [[[[2, 1]]]]
    candidate = roll_forwarding(
        "candidate", _trace(), anchored, (0,), 3, (0,), mode="priority",
    )
    dummy = roll_forwarding(
        "dummy", _trace(), anchored, (0,), 3, (0,), mode="dummy",
    )
    assert candidate.mean_loss == dummy.mean_loss == 0


def test_duplicate_forwarding_retains_extra_work_and_duplicates() -> None:
    arm = roll_forwarding(
        "flood", _trace(both_receive=True), _plan(2), (0,), 3, (0,), mode="flood",
    )
    work = arm.work_totals()
    assert arm.mean_loss == 0
    assert work["realized_relay_tx"] == 136
    assert work["sink_rx_frames"] == 136
    assert work["duplicate_sink_rx"] == 68
    assert work["multi_receiver_contention_packets"] == 68


def test_static_retry_has_explicit_capacity_and_realized_attempts() -> None:
    streams = _trace(both_receive=True).streams.copy()
    streams[:, 1, 3, 32::2] = 0
    trace = FlockLabPacketTrace((7,), (10, 11, 12, 13), streams, {"month": "synthetic"})
    arm = roll_static_retry("retry", trace, _plan(1), (0,), 3, (0,), 2)
    work = arm.work_totals()
    assert work["requested_source_tx_capacity"] == 136
    assert work["requested_relay_tx_capacity"] == 136
    assert 68 < work["realized_source_tx"] <= 136
    assert 68 < work["realized_relay_tx"] <= 136
    assert work["candidate_listen_windows"] == work["realized_source_tx"]
    assert work["sink_listen_windows"] == work["realized_source_tx"]


def test_independent_rotation_preserves_every_edge_suffix_marginal() -> None:
    streams = np.zeros((2, 4, 4, 100), dtype=np.uint8)
    for test in range(2):
        for node in range(4):
            streams[test, node, node] = 1
    streams[0, 0, 1, 32:42] = 1
    streams[0, 0, 2, 40:55] = 1
    streams[1, 0, 1, 55:68] = 1
    streams[1, 0, 2, 60:80] = 1
    trace = FlockLabPacketTrace((1, 2), (10, 11, 12, 13), streams, {"month": "x"})
    rotated = rotate_receiver_suffixes(trace, (0,), {0: (1, 2)})
    assert np.array_equal(rotated.streams[:, 0, 1:, :32], trace.streams[:, 0, 1:, :32])
    for relay in (1, 2):
        assert np.array_equal(
            rotated.streams[:, 0, relay, 32:].sum(axis=1),
            trace.streams[:, 0, relay, 32:].sum(axis=1),
        )
    assert not np.array_equal(rotated.streams[:, 0, 1, 32:], trace.streams[:, 0, 1, 32:])
    assert not trace.streams.flags.writeable and not rotated.streams.flags.writeable


def test_probe_plans_use_exact_thirty_two_native_outcomes() -> None:
    streams = np.ones((2, 12, 12, 100), dtype=np.uint8)
    trace = FlockLabPacketTrace(
        (1, 2), tuple(range(12)), streams, {"month": "synthetic"},
    )
    sources = (0,)
    pools = {0: (1, 2, 3)}
    relays = tuple(range(1, 11))
    first = {(0, relay): 0.5 for relay in pools[0]}
    second = {relay: 0.5 for relay in relays}
    plans = priority_plans(trace, sources, pools, relays, 11, first, second, (0, 5))
    assert set(plans) == {
        f"{name}_k{size}"
        for name in ("historical_prior", "uniform_32", "selected_two_stage_32")
        for size in (1, 2, 3)
    }
    for plan in plans.values():
        assert plan.probe_attempts == 32
        assert np.array_equal(plan.probe_successes, np.full((2, 2), 32))
        assert not plan.orders.flags.writeable


def test_runner_dry_run_is_explicit_and_write_free() -> None:
    config = load_opportunistic_pilot_config(CONFIG)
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
    assert payload["writes_output"] is False
    assert payload["consumed_exploratory"] is True
    assert payload["fresh_data"] is payload["learner"] is payload["simulator"] is False
    assert payload["hardware"] is False
    assert payload["candidate_sizes"] == [1, 2, 3]
    assert (output.read_bytes() if output.exists() else None) == before


def test_opportunistic_handwritten_files_stay_below_review_limit() -> None:
    for path in (
        ROOT / "src/autorole/data/p1r_flocklab_opportunistic_config.py",
        ROOT / "src/autorole/data/p1r_flocklab_opportunistic_mechanisms.py",
        ROOT / "src/autorole/data/p1r_flocklab_opportunistic.py",
        RUNNER,
        Path(__file__),
    ):
        assert len(path.read_text(encoding="utf-8").splitlines()) < 600
