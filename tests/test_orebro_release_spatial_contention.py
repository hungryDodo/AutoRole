from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from autorole.data.orebro_3dsen import load_orebro_3dsen, nominal_grid_edges
from autorole.data.orebro_release_detection_config import (
    load_orebro_release_detection_config,
)
from autorole.data.orebro_release_duplicate_suppression_config import (
    load_orebro_release_suppression_config,
)
from autorole.data.orebro_release_spatial_contention import (
    ColorSchedule,
    _resource_proxy,
    cyclic_slot_phase,
    evaluate_color_case,
    fit_first_crossing_colors,
    nominal_grid_colors,
    public_hash_colors,
    run_orebro_release_spatial_contention,
)
from autorole.data.orebro_release_spatial_contention_config import (
    load_orebro_release_spatial_contention_config,
    load_orebro_release_spatial_contention_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_spatial_contention.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_spatial_contention.py"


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


def test_config_freezes_parallel_mechanisms_resource_boundary_and_unopened_test() -> None:
    config = load_orebro_release_spatial_contention_config(CONFIG)
    assert config["mechanisms"]["nominal_grid_color_counts"] == [2, 3, 4]
    assert config["mechanisms"]["public_hash_color_counts"] == [2, 4, 8]
    assert config["mechanisms"]["nominal_grid_slot_phases"] == "all_cyclic_offsets"
    assert config["split"]["unopened_test_experiments"] == [4, 10]
    assert config["resource_proxy"]["measured_application_energy"] is False
    assert config["project_measurement_audit"]["protocol_matched_radio_capture_found"] is False
    bad = CONFIG.read_text(encoding="utf-8").replace(
        "nominal_grid_color_counts: [2, 3, 4]",
        "nominal_grid_color_counts: [2, 3, 4, 5]",
    )
    with pytest.raises(ValueError, match="mechanisms changed"):
        load_orebro_release_spatial_contention_config_text(bad)


def test_nominal_colorings_separate_every_public_grid_edge() -> None:
    edges = nominal_grid_edges()
    for count in (2, 3, 4):
        colors = nominal_grid_colors(count)
        assert all(colors[int(source)] != colors[int(target)] for source, target in edges.T)
    assert public_hash_colors(4) == public_hash_colors(4)
    assert public_hash_colors(2) != nominal_grid_colors(2)


def test_every_cyclic_slot_phase_preserves_grid_separation() -> None:
    edges = nominal_grid_edges()
    for count in (2, 3, 4):
        base = nominal_grid_colors(count)
        phases = {cyclic_slot_phase(base, count, phase) for phase in range(count)}
        assert len(phases) == count
        assert all(
            colors[int(source)] != colors[int(target)]
            for colors in phases
            for source, target in edges.T
        )


def test_train_cocrossing_fit_ignores_every_value_after_first_crossing() -> None:
    threshold = 10.0
    prefix = [[11.0, 12.0, 0.0]]
    first = fit_first_crossing_colors([_case(prefix)], threshold, 3)
    second = fit_first_crossing_colors(
        [_case(prefix + [[1_000.0, 1_000.0, 1_000.0]])], threshold, 3
    )
    assert first == second
    assert first[0] != first[1]


def test_color_schedule_suppresses_later_color_and_charges_its_listening() -> None:
    config = load_orebro_release_spatial_contention_config(CONFIG)
    threshold = float(config["parent"]["candidate_threshold"])
    colors = (0, 1, *([0] * 25))
    result = evaluate_color_case(
        _case([[threshold * 2.0, threshold * 2.0]]),
        ColorSchedule("test_color", 2, colors),
        config,
        candidate_threshold=threshold,
        network_seed=503,
    )
    assert result["attempted_reports"] == 1
    assert result["delivered_reports"] == 1
    assert result["suppressed_reports"] == 1
    assert result["peer_overhear_rx_frame_bytes"] == 8
    assert result["sink_listen_slots"] == 1
    assert result["sensor_listen_slots"] == 1
    assert result["alarm_transport_latency_us"] == 500


def test_same_color_collision_is_not_fused_or_retried_inside_the_block() -> None:
    config = load_orebro_release_spatial_contention_config(CONFIG)
    threshold = float(config["parent"]["candidate_threshold"])
    result = evaluate_color_case(
        _case([[threshold * 2.0, threshold * 2.0]]),
        ColorSchedule("test_color", 2, (0,) * 27),
        config,
        candidate_threshold=threshold,
        network_seed=503,
    )
    assert result["miss"] is True
    assert result["attempted_reports"] == 2
    assert result["delivered_reports"] == 0
    assert result["collision_slots"] == 1
    assert result["collided_tx_attempts"] == 2


def test_datasheet_proxy_does_not_double_count_frames_inside_listen_windows() -> None:
    config = load_orebro_release_spatial_contention_config(CONFIG)
    aggregate = {
        "tx_frame_bytes": 8,
        "ack_tx_frame_bytes": 4,
        "ack_rx_frame_bytes": 4,
        "sink_listen_slots": 1,
        "sensor_listen_slots": 1,
        "sink_rx_frame_bytes": 8,
        "peer_overhear_rx_frame_bytes": 8,
    }
    proxy = _resource_proxy(aggregate, config)
    assert proxy["data_tx_airtime_us"] == 64.0
    assert proxy["ack_tx_airtime_us"] == 32.0
    assert proxy["ack_rx_airtime_us"] == 32.0
    assert proxy["rx_listen_window_us"] == 1_000.0
    assert proxy["datasheet_radio_charge_nC"] == pytest.approx(
        4.8 * 96.0 + 4.6 * 1_032.0
    )


def test_real_source_parallel_matrix_selects_train_grid4_and_passes_exploratory_gate() -> None:
    config = load_orebro_release_spatial_contention_config(CONFIG)
    suppression = load_orebro_release_suppression_config(ROOT / config["parent"]["config"])
    detector = load_orebro_release_detection_config(
        ROOT / config["parent"]["detector_config"]
    )
    data = load_orebro_3dsen(
        "/home/dodo/projects/datasets", partitions=("train", "validation")
    )
    result = run_orebro_release_spatial_contention(data, config, suppression, detector)
    assert result["decision"] == "PROMOTE_NOMINAL_SPATIAL_COLORING_TO_FRESH_CONFIRMATION_DESIGN"
    selected_identity = result["train_parallel_screen"]["selected_nominal_grid"]
    assert selected_identity.startswith("nominal_grid_color:k4:p1:")
    selected = next(
        row
        for row in result["consumed_validation"]["color_arms"]
        if row["identity"] == selected_identity
    )
    aggregate = selected["aggregate"]
    assert aggregate["case_count"] == 40
    assert aggregate["mean_decision_loss_s"] == 45.0
    assert aggregate["attempted_payload_bytes"] == 40
    assert aggregate["collision_slots"] == 0
    assert aggregate["maximum_alarm_transport_latency_us"] == 1_500
    assert aggregate["datasheet_radio_charge_nC"] == pytest.approx(3_152_320.0)
    gate = result["consumed_validation"]["selected_gate"]
    assert gate["mean_task_gain"] == pytest.approx(0.8837209302325582)
    assert gate["exploratory_promotion_gate_pass"] is True
    assert gate["all_separate_axes_nonincrease"] is False
    phase_robustness = result["consumed_validation"][
        "selected_color_count_phase_robustness"
    ]
    assert phase_robustness["phase_count"] == 4
    assert phase_robustness["all_phases_pass"] is True
    assert result["resource_interpretation"]["datasheet_proxy_is_measured_energy"] is False
    replication = result["replication_interpretation"]
    assert replication["validation_source_experiments"] == 2
    assert replication["validation_detector_case_rows"] == 10
    assert replication["network_seed_repetitions"] == 4
    assert replication["network_seed_repetitions_are_not_independent_task_units"] is True
    assert replication["statistical_interval_claim"] is False


def test_runner_default_is_nonwriting(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("orebro_spatial_contention_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main([]) == 0
    output = capsys.readouterr().out
    assert '"parallel_color_specs": 15' in output
    assert '"scientific_run": false' in output
    assert '"writes_output": false' in output
