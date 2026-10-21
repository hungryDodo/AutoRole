from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_burst_feedback_config import (
    load_burst_feedback_config,
)
from autorole.data.p1r_flocklab_burst_feedback_mechanisms import (
    causal_ack_lease_mask,
    exact_packet_oracle_mask,
    packet_delivery_bits,
    roll_burst_mask,
)
from autorole.data.p1r_flocklab_opportunistic_mechanisms import PriorityPlan


def test_shared_case_gains_partition_and_zero_reference():
    from types import SimpleNamespace
    from autorole.data import (
        p1r_flocklab_adaptive_receivers as adaptive,
        p1r_flocklab_burst_feedback as burst,
        p1r_flocklab_cross_month as common,
    )

    assert adaptive._case_gains is burst._case_gains is common._case_gains
    ref = SimpleNamespace(
        losses=np.zeros((1, 5)), per_test_loss=np.array([2., 2., 2., 4., 4.])
    )
    candidate = SimpleNamespace(per_test_loss=np.ones(5))
    assert common._case_gains(ref, candidate, 2) == [0.5, 0.75]
    with pytest.raises(ValueError, match='partition'):
        common._case_gains(ref, candidate, 6)
    ref.per_test_loss[:] = 0
    with pytest.raises(ValueError, match='denominator'):
        common._case_gains(ref, candidate, 2)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_native_burst_feedback_ceiling.yaml"
RUNNER = ROOT / "scripts/data/run_p1r_flocklab_burst_feedback.py"


def _bits() -> tuple[np.ndarray, np.ndarray]:
    one = np.ones((1, 1, 16, 68), dtype=bool)
    two = one.copy()
    return one, two


def _trace_and_plans() -> tuple[FlockLabPacketTrace, PriorityPlan, PriorityPlan]:
    nodes = 19
    streams = np.zeros((1, nodes, nodes, 100), dtype=np.uint8)
    streams[:, np.arange(nodes), np.arange(nodes), :] = 1
    streams[:, :16, 16, 32:] = 1
    streams[:, 16, 18, 32:] = 1
    probes = np.zeros((6, 1), dtype=np.int32)
    primary = PriorityPlan(
        "k1", np.full((6, 1, 16, 1), 16, dtype=np.int16),
        32, probes.copy(), True, True, "test",
    )
    expanded_orders = np.empty((6, 1, 16, 2), dtype=np.int16)
    expanded_orders[..., 0] = 16
    expanded_orders[..., 1] = 17
    expanded = PriorityPlan(
        "k2", expanded_orders, 32, probes.copy(), True, True, "test",
    )
    trace = FlockLabPacketTrace(
        (7,), tuple(range(nodes)), streams, {"synthetic_fixture": True},
    )
    return trace, primary, expanded


def test_config_freezes_parallel_fast_mechanisms_and_consumed_boundary(
    tmp_path: Path,
) -> None:
    config = load_burst_feedback_config(CONFIG)
    assert config.leases == (1, 2, 4, 8, 16)
    assert config.budget_modes == ("sparse", "static_fill")
    assert config.budget == 6
    assert config.minimum_gain == 0.05
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "same_packet_outcome_hidden: true",
            "same_packet_outcome_hidden: false",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="information boundary"):
        load_burst_feedback_config(changed)


def test_exact_packet_oracle_holds_budget_and_prefers_realized_gain() -> None:
    one, two = _bits()
    one[0, 0, 12, 3] = False
    two[0, 0, 12, 3] = True
    one[0, 0, 1, 3] = True
    two[0, 0, 1, 3] = False
    fit_order = tuple(range(16))
    mask = exact_packet_oracle_mask(one, two, 6, fit_order)
    assert np.all(mask.sum(axis=2) == 6)
    assert mask[0, 0, 12, 3]
    assert not mask[0, 0, 1, 3]
    assert np.flatnonzero(mask[0, 0, :, 0]).tolist() == list(range(6))


def test_ack_action_cannot_see_current_outcome_but_changes_next_packet() -> None:
    left_one, left_two = _bits()
    right_one, right_two = _bits()
    right_one[0, 0, 9, 5] = False
    right_two[0, 0, 9, 5] = False
    left = causal_ack_lease_mask(
        left_one, left_two, 6, tuple(range(16)), 1, static_fill=False,
    )
    right = causal_ack_lease_mask(
        right_one, right_two, 6, tuple(range(16)), 1, static_fill=False,
    )
    assert np.array_equal(left[..., :6], right[..., :6])
    assert not left[0, 0, 9, 6]
    assert right[0, 0, 9, 6]
    assert np.array_equal(left[..., :5], right[..., :5])


def test_ack_lease_is_a_bounded_persistent_responsibility() -> None:
    one, two = _bits()
    one[0, 0, 4, 0] = False
    two[0, 0, 4, 0] = False
    mask = causal_ack_lease_mask(
        one, two, 6, tuple(range(16)), 4, static_fill=False,
    )
    assert mask[0, 0, 4, :6].tolist() == [False, True, True, True, True, False]
    assert np.all(mask.sum(axis=2) <= 6)


def test_static_fill_uses_exact_budget_without_changing_causal_trigger() -> None:
    one, two = _bits()
    one[0, 0, 9, 0] = False
    two[0, 0, 9, 0] = False
    sparse = causal_ack_lease_mask(
        one, two, 6, tuple(range(16)), 2, static_fill=False,
    )
    filled = causal_ack_lease_mask(
        one, two, 6, tuple(range(16)), 2, static_fill=True,
    )
    assert np.all(filled.sum(axis=2) == 6)
    assert sparse[0, 0, 9, 1] and filled[0, 0, 9, 1]
    assert filled[0, 0, 9, 2]


def test_native_rollout_and_feedback_accounting_keep_distinct_axes() -> None:
    trace, primary, expanded = _trace_and_plans()
    sources = tuple(range(16))
    offsets = (0, 5, 10, 15, 20, 25)
    one, two = packet_delivery_bits(trace, primary, expanded, sources, 18, offsets)
    assert np.all(one) and not np.any(two != one)
    mask = np.zeros((6, 1, 16, 68), dtype=bool)
    mask[:, :, :6, :] = True
    result = roll_burst_mask(
        "causal", trace, primary, expanded, sources, 18, offsets, mask,
        causal=True, selectable=True, feedback_enabled=True,
        boundary="test", ack_payload_bytes=1, ack_link_hops=2,
    )
    assert result.arm.mean_loss == 0
    assert result.arm.mean_work()["backup_listen_windows"] == 408
    feedback = result.mean_feedback_work()
    assert feedback["feedback_decision_windows"] == 1088
    assert feedback["feedback_ack_success_events"] == 1088
    assert feedback["feedback_ack_link_transmissions_lower_bound"] == 2176
    assert feedback["feedback_timeout_windows"] == 0
    assert "feedback_decision_windows" not in result.arm.mean_work()


def test_runner_dry_run_is_explicit_and_write_free() -> None:
    config = load_burst_feedback_config(CONFIG)
    output = ROOT / config.output_json
    before = output.read_bytes() if output.exists() else None
    environment = dict(os.environ)
    environment.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    completed = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(RUNNER), "--dry-run"],
        cwd=ROOT, env=environment, check=True, capture_output=True, text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and payload["ack_leases"] == [1, 2, 4, 8, 16]
    assert payload["ack_budget_modes"] == ["sparse", "static_fill"]
    assert payload["writes_output"] is payload["fresh_data"] is False
    assert payload["learner"] is payload["simulator"] is payload["hardware"] is False
    assert (output.read_bytes() if output.exists() else None) == before


def test_burst_feedback_files_stay_below_review_limit() -> None:
    paths = (
        ROOT / "src/autorole/data/p1r_flocklab_burst_feedback_config.py",
        ROOT / "src/autorole/data/p1r_flocklab_burst_feedback_mechanisms.py",
        ROOT / "src/autorole/data/p1r_flocklab_burst_feedback.py",
        RUNNER,
        Path(__file__),
    )
    assert all(len(path.read_text(encoding="utf-8").splitlines()) < 600 for path in paths)
