from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_ordered_graph import (
    LEGAL_STATIC_CONTROLS,
    decode_graph_signatures,
    evaluate_ordered_graph_gate,
    exact_decoder_static_subset,
    fit_priority_edges,
    graph_arm,
    load_ordered_graph_config,
    ordered_report_mask,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_ordered_graph_pilot.yaml"


def test_config_freezes_real_label_split_protocol_and_claim_boundaries() -> None:
    config = load_ordered_graph_config(CONFIG)

    assert config["split"]["fit_events"] == 8
    assert config["split"]["validation_events"] == 6
    assert config["split"]["evaluation_2019_opened"] is False
    assert config["ordered_reporting"]["reports_per_step"] == 4
    assert tuple(config["controls"][:3]) == LEGAL_STATIC_CONTROLS
    assert config["boundaries"]["nominal_hydraulic_graph_is_not_radio"] is True
    assert config["boundaries"]["payload_count_is_not_bytes_or_energy"] is True


def test_ordered_reporting_is_hard_bounded_and_future_prefix_invariant() -> None:
    scores = np.asarray(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.9, 0.2, 0.8, 0.1, 0.7],
            [0.3, 0.4, 0.2, 0.8, 0.1],
            [0.4, 0.3, 0.9, 0.2, 0.1],
        ]
    )
    edges = fit_priority_edges(scores, start=0, stop=2, bins=4)
    selected, completion = ordered_report_mask(
        scores, priority_edges=edges, reports_per_step=2
    )
    poisoned = scores.copy()
    poisoned[3] = 1e6
    selected_poisoned, completion_poisoned = ordered_report_mask(
        poisoned, priority_edges=edges, reports_per_step=2
    )

    assert np.array_equal(np.sum(selected, axis=1), np.full(4, 2))
    assert np.array_equal(selected[:3], selected_poisoned[:3])
    assert np.array_equal(completion[:3], completion_poisoned[:3])
    assert np.all(completion > 0)


def test_graph_decoder_removes_a_free_common_offset() -> None:
    signatures = np.asarray(
        [
            [1.0, 0.6, 0.2, 0.05],
            [0.05, 0.2, 0.6, 1.0],
        ]
    )
    maxima = np.asarray([[8.0, 6.8, 5.6, 5.15]])

    baseline = decode_graph_signatures(maxima, signatures, minimum_sensors=3)
    shifted = decode_graph_signatures(maxima + 123.0, signatures, minimum_sensors=3)

    assert baseline.tolist() == [0]
    assert np.array_equal(baseline, shifted)


def test_exact_static_subset_matches_brute_force_graph_decoder() -> None:
    signatures = np.asarray(
        [
            [1.0, 0.8, 0.4, 0.2, 0.0],
            [0.0, 0.2, 0.4, 0.8, 1.0],
            [0.3, 0.9, 0.1, 0.7, 0.2],
        ]
    )
    maxima = np.asarray(
        [
            2.0 + 4.0 * signatures[0],
            5.0 + 3.0 * signatures[1],
        ]
    )
    errors = np.asarray([[0, 5, 3], [5, 0, 3]])
    link_ids = ("a", "b", "c")

    selected = exact_decoder_static_subset(maxima, signatures, errors, k=3, batch_size=2)
    brute = min(
        combinations(range(5), 3),
        key=lambda subset: (
            graph_arm(
                "brute",
                maxima[:, subset],
                signatures[:, subset],
                errors,
                link_ids,
                minimum_sensors=3,
            )["mean_localization_hops"],
            subset,
        ),
    )

    assert selected == brute


def _arm(loss: int, *, delay: float = 2.0, maximum_sensor: float = 10.0) -> dict[str, object]:
    return {
        "localization_hops": [loss] * 6,
        "mean_localization_hops": float(loss),
        "detection_delay_steps": [int(delay)] * 6,
        "mean_censored_detection_delay_steps": delay,
        "detection_failures": 0,
        "maximum_sensor_mean_hops": maximum_sensor,
    }


def _protocol() -> dict[str, float]:
    return {
        "mean_payload_reports_per_step": 4.0,
        "p95_payload_reports_per_step": 4.0,
        "maximum_payload_reports_per_step": 4.0,
        "maximum_stop_broadcasts_per_step": 1.0,
    }


def test_gate_promotes_only_casewise_specific_bounded_improvement() -> None:
    config = load_ordered_graph_config(CONFIG)
    candidate = _arm(4, delay=1.0)
    controls = {name: _arm(8) for name in LEGAL_STATIC_CONTROLS}
    placebo_candidate = _arm(10)
    placebo_controls = {name: _arm(8) for name in LEGAL_STATIC_CONTROLS}

    result = evaluate_ordered_graph_gate(
        candidate=candidate,
        controls=controls,
        placebo_candidate=placebo_candidate,
        placebo_controls=placebo_controls,
        protocol=_protocol(),
        gate=config["gate"],
    )

    assert result["decision"] == "PROMOTE_EXPLICIT_CONTENTION_AND_CENSORED_GRAPH_ESTIMATOR"
    assert result["event_wins"] == 6
    assert all(result["checks"].values())


def test_gate_routes_decoder_only_insight_to_bounded_common_factor_rework() -> None:
    config = load_ordered_graph_config(CONFIG)
    candidate = _arm(7, delay=1.0, maximum_sensor=9.0)
    controls = {name: _arm(8) for name in LEGAL_STATIC_CONTROLS}
    placebo_candidate = _arm(10)
    placebo_controls = {name: _arm(8) for name in LEGAL_STATIC_CONTROLS}

    result = evaluate_ordered_graph_gate(
        candidate=candidate,
        controls=controls,
        placebo_candidate=placebo_candidate,
        placebo_controls=placebo_controls,
        protocol=_protocol(),
        gate=config["gate"],
    )

    assert result["decision"] == "REWORK_PAID_COMMON_FACTOR"
    assert not result["checks"]["localization_gain"]


def test_gate_does_not_count_tying_a_perfect_reference_as_improvement() -> None:
    config = load_ordered_graph_config(CONFIG)
    candidate = _arm(4, delay=1.0)
    candidate["localization_hops"] = [0, 4, 4, 4, 4, 4]
    candidate["mean_localization_hops"] = 20.0 / 6.0
    controls = {name: _arm(8) for name in LEGAL_STATIC_CONTROLS}
    for control in controls.values():
        control["localization_hops"] = [0, 8, 8, 8, 8, 8]
        control["mean_localization_hops"] = 40.0 / 6.0
    result = evaluate_ordered_graph_gate(
        candidate=candidate,
        controls=controls,
        placebo_candidate=_arm(10),
        placebo_controls={name: _arm(8) for name in LEGAL_STATIC_CONTROLS},
        protocol=_protocol(),
        gate=config["gate"],
    )

    assert result["event_case_gains"][0] == 0.0
    assert result["event_wins"] == 5


def test_cli_dry_run_does_not_open_source_or_write_output() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_ordered_graph.py", "--dry-run"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)

    assert payload["ready"] is True
    assert payload["evaluation_2019_opened"] is False
    assert payload["writes_output"] is False
    assert payload["training"] is False
    assert payload["hardware"] is False


def test_config_rejects_protocol_mutation(tmp_path: Path) -> None:
    value = CONFIG.read_text(encoding="utf-8").replace(
        "priority_bin_grid: [4, 8, 16]", "priority_bin_grid: [4, 8, 32]"
    )
    path = tmp_path / "mutated.yaml"
    path.write_text(value, encoding="utf-8")

    with pytest.raises(ValueError, match="protocol changed"):
        load_ordered_graph_config(path)
