from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_predictive_models import (
    MomentBeliefSelector,
    PredictiveBeliefSpec,
    moment_summary_from_codes,
    simulate_predictive_actions,
    topk_summary_from_codes,
)
from autorole.data.spatial_event_predictive_protocol import (
    run_predictive_moment_protocol,
    run_predictive_topk_protocol,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((
    ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
).read_text())


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray([
        [0.0, 0.0], [1.0, 0.1], [2.0, 0.0],
        [0.0, 1.0], [1.0, 1.1], [2.0, 1.0],
    ])
    codes = np.full((25, 6), 20, dtype=np.uint8)
    for step in range(len(codes)):
        center = min(step // 4, 5)
        codes[step, center] = 220
        if center > 0:
            codes[step, center - 1] = 110
    codes[7, 2] = 255
    return codes, coords


def test_predictive_specs_reject_inert_or_invalid_parameters() -> None:
    spec = PredictiveBeliefSpec(kind="alpha_beta", alpha=0.5, beta=0.25)
    assert len(spec.model_sha256) == 64
    assert spec.model_sha256 == PredictiveBeliefSpec(
        kind="alpha_beta", alpha=0.5, beta=0.25
    ).model_sha256
    with pytest.raises(ValueError, match="invalid"):
        PredictiveBeliefSpec(kind="alpha_beta", alpha=1.2)
    with pytest.raises(ValueError, match="inert"):
        PredictiveBeliefSpec(kind="kalman_nearest", alpha=0.5)
    with pytest.raises(ValueError, match="inert"):
        PredictiveBeliefSpec(kind="kalman_expected_capture", information_gain_weight=1.0)


@pytest.mark.parametrize("kind,codec", [
    ("position_only", "moment"),
    ("position_only", "exact_topk"),
    ("alpha_beta", "exact_topk"),
    ("kalman_nearest", "exact_topk"),
    ("kalman_expected_capture", "exact_topk"),
    ("kalman_information_gain", "exact_topk"),
])
def test_every_parallel_belief_is_causal_finite_and_budgeted(kind: str, codec: str) -> None:
    codes, coords = _inputs()
    options = {}
    if kind == "alpha_beta":
        options = {"alpha": 0.5, "beta": 0.25}
    if kind == "kalman_information_gain":
        options = {"information_gain_weight": 0.5}
    spec = PredictiveBeliefSpec(kind=kind, **options)
    actions, trace = simulate_predictive_actions(
        codes, coords, k=2, fallback=(0, 5), cadence=4, sigma_m=1.0,
        trigger_code=51, spec=spec, codec=codec,
    )
    assert len(actions) == 24
    assert len(trace) == 6
    assert all(len(row) == 2 and len(set(row)) == 2 for row in actions)
    assert all(0 <= node < 6 for row in actions for node in row)
    assert all(
        item["prediction_xy"] is None
        or np.all(np.isfinite(item["prediction_xy"]))
        for item in trace
    )

    poisoned = codes.copy()
    poisoned[13:] = np.roll(poisoned[13:], 3, axis=1)
    repeated, _ = simulate_predictive_actions(
        poisoned, coords, k=2, fallback=(0, 5), cadence=4, sigma_m=1.0,
        trigger_code=51, spec=spec, codec=codec,
    )
    assert actions[:13] == repeated[:13]


def test_no_loss_protocol_matches_analytic_moment_actions_and_accounts_work() -> None:
    codes, coords = _inputs()
    tree = build_geometry_tree(coords, neighbors=3, maximum_hops=4)
    spec = PredictiveBeliefSpec(
        kind="kalman_expected_capture",
        process_variance_over_sigma2=0.001,
        observation_variance_over_sigma2=0.1,
    )
    expected, trace = simulate_predictive_actions(
        codes, coords, k=2, fallback=(0, 5), cadence=4, sigma_m=1.0,
        trigger_code=51, spec=spec,
    )
    result = run_predictive_moment_protocol(
        "kalman_expected_capture_spatial_moment",
        codes,
        tree,
        coords,
        k=2,
        static=(0, 5),
        trigger_code=51,
        transport_config=BASE["transport"],
        loss_config=BASE["transport"]["profiles"]["no_loss"],
        seed=77,
        cadence=4,
        sigma_m=1.0,
        spec=spec,
    )
    assert result.protocol.requested_actions == expected
    assert result.protocol.realized_actions == expected
    assert result.belief_trace == trace
    totals = result.protocol.work["totals"]
    assert totals["origin_payload_bytes"] > 0
    assert totals["tx_frame_bytes"] > totals["origin_payload_bytes"]
    assert totals["scheduled_receive_window_us"] > 0


def test_moment_decoder_rejects_coordinate_or_wire_mismatch() -> None:
    codes, coords = _inputs()
    summary = moment_summary_from_codes(codes[0], coords, trigger_code=51)
    selector = MomentBeliefSelector(
        PredictiveBeliefSpec(kind="position_only"),
        coords,
        k=2,
        fallback=(0, 5),
        cadence=4,
        sigma_m=1.0,
        trigger_code=51,
    )
    with pytest.raises(ValueError, match="coordinates changed"):
        selector.select_from_moment(summary, np.zeros_like(coords, dtype=np.uint8))
    invalid = codes[0].astype(np.int16)
    with pytest.raises(ValueError, match="codes changed"):
        moment_summary_from_codes(invalid, coords, trigger_code=51)
    assert len(topk_summary_from_codes(codes[0], trigger_code=51, k=2).entries) <= 2


def test_background_gate_resets_stale_velocity_before_a_new_event() -> None:
    codes, coords = _inputs()
    codes[8:16] = 0
    spec = PredictiveBeliefSpec(
        kind="alpha_beta", alpha=1.0, beta=1.0,
        minimum_summary_weight=20, reset_after_rejected_cuts=1,
    )
    _, trace = simulate_predictive_actions(
        codes, coords, k=2, fallback=(0, 5), cadence=4, sigma_m=1.0,
        trigger_code=51, spec=spec, codec="exact_topk",
    )
    assert trace[2]["measurement_available"] is False
    assert trace[2]["prediction_xy"] is None
    assert trace[3]["measurement_available"] is False
    assert trace[4]["measurement_available"] is True


@pytest.mark.parametrize("codec", ["moment", "exact_topk"])
def test_each_paid_codec_matches_its_no_loss_analytic_actions(codec: str) -> None:
    codes, coords = _inputs()
    tree = build_geometry_tree(coords, neighbors=3, maximum_hops=4)
    spec = PredictiveBeliefSpec(
        kind="kalman_expected_capture",
        process_variance_over_sigma2=0.001,
        observation_variance_over_sigma2=0.1,
        minimum_summary_weight=10,
    )
    expected, trace = simulate_predictive_actions(
        codes, coords, k=2, fallback=(0, 5), cadence=4, sigma_m=1.0,
        trigger_code=51, spec=spec, codec=codec,
    )
    execute = run_predictive_moment_protocol if codec == "moment" else run_predictive_topk_protocol
    result = execute(
        f"predictive_{codec}", codes, tree, coords, k=2, static=(0, 5),
        trigger_code=51, transport_config=BASE["transport"],
        loss_config=BASE["transport"]["profiles"]["no_loss"], seed=91,
        cadence=4, sigma_m=1.0, spec=spec,
    )
    assert result.protocol.requested_actions == expected
    assert result.protocol.realized_actions == expected
    assert result.belief_trace == trace
