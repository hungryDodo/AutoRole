from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from autorole.data.orebro_release_duplicate_suppression_config import (
    load_orebro_release_suppression_config,
    load_orebro_release_suppression_config_text,
)
from autorole.data.orebro_release_suppression_protocol import (
    SuppressionSpec,
    evaluate_protocol_case,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_duplicate_suppression.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_duplicate_suppression.py"


def _case(values: list[list[float]], *, start: int = 20) -> dict[str, object]:
    scores = np.zeros((len(values), 27), dtype=np.float64)
    scores[:, : len(values[0])] = np.asarray(values, dtype=np.float64)
    scores.setflags(write=False)
    return {
        "experiment_id": 5,
        "monitoring_start_block": start,
        "scores": scores,
        "feature_trace_sha256": "a" * 64,
    }


def _evaluate(row: dict[str, object], spec: SuppressionSpec) -> dict[str, object]:
    config = load_orebro_release_suppression_config(CONFIG)
    parent = config["parent"]
    return evaluate_protocol_case(
        row,
        spec,
        config,
        candidate_threshold=float(parent["candidate_threshold"]),
        static_nodes=tuple(parent["static_nodes"]),
        static_threshold=float(parent["static_threshold"]),
        round_robin_threshold=float(parent["round_robin_threshold"]),
        network_seed=503,
    )


def test_config_freezes_parent_partition_parallel_mechanisms_and_boundaries() -> None:
    config = load_orebro_release_suppression_config(CONFIG)
    assert config["split"]["unopened_test_experiments"] == [4, 10]
    assert len(config["transport"]["train_network_seeds"]) == 4
    assert len(config["transport"]["validation_network_seeds"]) == 4
    assert config["boundaries"]["single_hop_mutual_overhearing_is_analytic_assumption"]
    bad = CONFIG.read_text(encoding="utf-8").replace(
        "shared_contention_window_slots: [4, 8]",
        "shared_contention_window_slots: [2, 4, 8]",
    )
    with pytest.raises(ValueError, match="transport changed"):
        load_orebro_release_suppression_config_text(bad)


def test_unique_priority_timer_suppresses_duplicate_and_charges_overhearing() -> None:
    threshold = 22.304833672017555
    row = _case([[threshold * 2.0, threshold * 64.0]])
    result = _evaluate(
        row,
        SuppressionSpec("unique_priority_timer", "unique_priority_timer", 6 * 27),
    )
    assert result["decision_loss_s"] == 30.0
    assert result["attempted_reports"] == 1
    assert result["delivered_reports"] == 1
    assert result["suppressed_reports"] == 1
    assert result["peer_overhear_rx_frame_bytes"] == 8
    assert result["sensor_listen_slots"] == 3
    assert result["alarm_transport_latency_us"] == 1_000


def test_shared_slot_collision_retries_only_on_next_detector_block() -> None:
    threshold = 22.304833672017555
    row = _case([[threshold * 2.0, threshold * 2.0]] * 2)
    result = _evaluate(
        row,
        SuppressionSpec("weighted_backoff", "weighted_backoff", 1, score_exponent=0.0),
    )
    assert result["miss"] is True
    assert result["attempted_reports"] == 4
    assert result["collision_slots"] == 2
    assert result["collided_tx_attempts"] == 4
    assert result["delivered_reports"] == 0
    assert result["tx_frame_bytes"] == 32


def test_unsuppressed_control_retains_duplicate_attempts_without_free_fusion() -> None:
    threshold = 22.304833672017555
    result = _evaluate(
        _case([[threshold * 2.0, threshold * 3.0]]),
        SuppressionSpec("unsuppressed", "unsuppressed", 27),
    )
    assert result["attempted_reports"] == 2
    assert result["delivered_reports"] == 2
    assert result["tx_frame_bytes"] == 16
    assert result["sink_rx_frame_bytes"] == 16
    assert result["ack_tx_frame_bytes"] == 8
    assert result["sensor_listen_slots"] == 0


def test_keyed_backoff_is_reproducible_and_future_blocks_cannot_backfill() -> None:
    threshold = 22.304833672017555
    prefix = [[threshold * 2.0, threshold * 2.0]]
    spec = SuppressionSpec("weighted_backoff", "weighted_backoff", 4, score_exponent=0.25)
    first = _evaluate(_case(prefix), spec)
    second = _evaluate(_case(prefix + [[1e9, 1e9]]), spec)
    assert first["first_alarm_relative_block"] == second["first_alarm_relative_block"]
    assert first["first_alarm_slot"] == second["first_alarm_slot"]
    assert first["attempted_reports"] == second["attempted_reports"]


def test_runner_default_is_nonwriting(capsys) -> None:
    spec = importlib.util.spec_from_file_location("orebro_suppression_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main([]) == 0
    output = capsys.readouterr().out
    assert '"parallel_backoff_specs": 6' in output
    assert '"scientific_run": false' in output
    assert '"writes_output": false' in output

