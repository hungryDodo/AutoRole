from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_triggered_protocol import run_event_triggered_pair


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load(
    (ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml").read_text()
)


def _inputs() -> tuple[np.ndarray, object, np.ndarray, dict]:
    coords = np.random.default_rng(10).normal(size=(12, 2)) * 20.0
    tree = build_geometry_tree(coords, neighbors=5, maximum_hops=3)
    common = {
        "k": 4, "static": (0, 1, 2, 3), "trigger_code": 51,
        "delta_code": 16, "maximum_silence_steps": 8, "cache_ttl_steps": 8,
        "transport_config": CONFIG["transport"],
        "loss_config": CONFIG["transport"]["profiles"]["no_loss"], "seed": 77,
    }
    return np.zeros((24, 12), dtype=np.uint8), tree, coords, common


def test_local_trigger_cannot_use_future_or_below_threshold_values() -> None:
    codes, tree, coords, common = _inputs()
    codes[2:7, 8] = 120
    first = run_event_triggered_pair(codes, tree, coords, **common)
    future = codes.copy()
    future[12:16, 10] = 200
    second = run_event_triggered_pair(future, tree, coords, **common)
    assert first.persistent.requested_actions[:12] == second.persistent.requested_actions[:12]
    assert first.persistent.requested_actions[12:] != second.persistent.requested_actions[12:]
    quiet = codes.copy()
    quiet[:, 5] = 50
    third = run_event_triggered_pair(quiet, tree, coords, **common)
    assert third.persistent.shared_trigger_trace_sha256 == (
        first.persistent.shared_trigger_trace_sha256
    )
    assert third.persistent.requested_actions == first.persistent.requested_actions


def test_persistent_and_reset_decoders_share_exact_updates_but_can_choose_differently() -> None:
    codes, tree, coords, common = _inputs()
    codes[1:9, 8] = 180
    codes[5:13, 11] = 220
    pair = run_event_triggered_pair(codes, tree, coords, **common)
    assert pair.persistent.shared_trigger_trace_sha256 == pair.reset_state.shared_trigger_trace_sha256
    assert pair.persistent.uplink_work == pair.reset_state.uplink_work
    assert pair.persistent.local_trigger_events == pair.reset_state.local_trigger_events
    assert pair.persistent.requested_actions != pair.reset_state.requested_actions
    assert pair.persistent.persistent_sink_state
    assert not pair.reset_state.persistent_sink_state


def test_larger_delta_reduces_triggered_updates_without_changing_full_denominator() -> None:
    codes, tree, coords, common = _inputs()
    ramp = np.arange(60, 152, 4, dtype=np.uint8)
    codes[: len(ramp), 9] = ramp
    frequent = run_event_triggered_pair(codes, tree, coords, **{**common, "delta_code": 4})
    sparse = run_event_triggered_pair(codes, tree, coords, **{**common, "delta_code": 32})
    assert sparse.persistent.local_trigger_events < frequent.persistent.local_trigger_events
    assert sparse.persistent.work["totals"]["tx_frame_bytes"] < (
        frequent.persistent.work["totals"]["tx_frame_bytes"]
    )
    assert len(sparse.persistent.requested_actions) == len(codes) - 1
    assert sparse.persistent.rich_sensing_requests == (len(codes) - 1) * common["k"]


def test_maximum_silence_reprobes_a_persistent_local_event() -> None:
    codes, tree, coords, common = _inputs()
    codes[:, 7] = 100
    pair = run_event_triggered_pair(
        codes, tree, coords, **{**common, "delta_code": 64, "maximum_silence_steps": 5}
    )
    assert pair.persistent.local_trigger_events == 5
    assert pair.persistent.decision_updates == 5


def test_missing_local_value_never_emits_a_trigger() -> None:
    codes, tree, coords, common = _inputs()
    codes[:, 6] = 255
    pair = run_event_triggered_pair(codes, tree, coords, **common)
    assert pair.persistent.local_trigger_events == 0
    assert pair.persistent.local_update_deliveries == 0
    assert pair.persistent.requested_actions == ((0, 1, 2, 3),) * (len(codes) - 1)
