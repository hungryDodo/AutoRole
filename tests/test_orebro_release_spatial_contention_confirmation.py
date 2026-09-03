from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from autorole.data.orebro_release_spatial_contention import (
    ColorSchedule,
    cyclic_slot_phase,
    nominal_grid_colors,
)
from autorole.data.orebro_release_spatial_contention_confirmation import (
    componentwise_positive_proxy_dominance,
    evaluate_confirmation_gate,
)
from autorole.data.orebro_release_spatial_contention_confirmation_config import (
    load_orebro_spatial_confirmation_config,
    load_orebro_spatial_confirmation_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_spatial_contention_confirmation.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_spatial_contention_confirmation.py"


def _arm(
    identity: str,
    *,
    loss: float,
    latency: int,
    charge: float,
    listen: int,
    payload: int = 2,
    feature: str = "a" * 64,
) -> dict[str, object]:
    rows = [
        {
            "experiment_id": experiment_id,
            "monitoring_start_block": 10,
            "network_seed": 907,
            "feature_trace_sha256": feature,
        }
        for experiment_id in (4, 10)
    ]
    aggregate = {
        "mean_decision_loss_s": loss,
        "false_alarm_rate": 0.0,
        "miss_rate": 0.0,
        "attempted_payload_bytes": payload,
        "maximum_alarm_transport_latency_us": latency,
        "datasheet_radio_charge_nC": charge,
        "tx_frame_bytes": 16,
        "ack_tx_frame_bytes": 8,
        "ack_rx_frame_bytes": 8,
        "sink_listen_slots": listen,
        "sensor_listen_slots": 0,
    }
    return {
        "identity": identity,
        "aggregate": aggregate,
        "by_experiment": [
            {
                "experiment_id": experiment_id,
                **aggregate,
            }
            for experiment_id in (4, 10)
        ],
        "case_rows": rows,
    }


def test_config_freezes_parent_candidate_test_roster_and_nearest_prior_work() -> None:
    config = load_orebro_spatial_confirmation_config(CONFIG)
    assert config["confirmation"]["test_experiments"] == [4, 10]
    assert config["confirmation"]["no_refit_selection_or_threshold_change"] is True
    assert config["frozen_candidate"]["identity"] == "nominal_grid_color:k4:p1:e600b63228a8"
    assert [row["url"] for row in config["research_basis"]] == [
        "https://doi.org/10.1109/TMC.2009.59",
        "https://doi.org/10.1016/j.pmcj.2009.04.003",
        "https://doi.org/10.1016/j.tcs.2014.05.016",
    ]
    bad = CONFIG.read_text(encoding="utf-8").replace(
        "test_network_seeds: [907, 1009, 1103, 1201]",
        "test_network_seeds: [1]",
    )
    with pytest.raises(ValueError, match="confirmation changed"):
        load_orebro_spatial_confirmation_config_text(bad)


def test_frozen_candidate_is_exact_train_selected_cyclic_grid_schedule() -> None:
    config = load_orebro_spatial_confirmation_config(CONFIG)
    frozen = config["frozen_candidate"]
    colors = cyclic_slot_phase(nominal_grid_colors(4), 4, 1)
    schedule = ColorSchedule("nominal_grid_color", 4, colors, slot_phase=1)
    assert list(colors) == frozen["node_colors"]
    assert schedule.identity == frozen["identity"]
    assert schedule.mapping_sha256 == frozen["mapping_sha256"]


def test_positive_coefficient_dominance_is_symbolic_not_a_tuned_energy_weight() -> None:
    candidate = _arm("candidate", loss=1.0, latency=1, charge=2.0, listen=2)
    reference = _arm("reference", loss=1.0, latency=2, charge=9.0, listen=9)
    result = componentwise_positive_proxy_dominance(
        candidate["aggregate"], reference["aggregate"]
    )
    assert result["dominates_for_shared_positive_coefficients"] is True
    assert result["measured_energy_claim"] is False
    candidate["aggregate"]["ack_rx_frame_bytes"] = 9
    assert componentwise_positive_proxy_dominance(
        candidate["aggregate"], reference["aggregate"]
    )["dominates_for_shared_positive_coefficients"] is False


def test_confirmation_gate_uses_same_information_and_coverage_references() -> None:
    config = load_orebro_spatial_confirmation_config(CONFIG)
    candidate = _arm("candidate", loss=40.0, latency=1_500, charge=3.0, listen=3)
    unique = _arm(config["primary_reference"], loss=40.0, latency=60_000, charge=100.0, listen=100)
    static = _arm(config["coverage_reference"], loss=100.0, latency=2_000, charge=4.0, listen=4)
    gate = evaluate_confirmation_gate(candidate, unique, static, config)
    assert gate["all_checks_pass"] is True
    assert gate["task_gain_vs_static_overall"] == pytest.approx(0.6)
    assert all(gate["task_not_worse_than_unique_by_experiment"].values())
    poisoned = _arm("candidate", loss=40.0, latency=1_500, charge=3.0, listen=3, feature="b" * 64)
    with pytest.raises(ValueError, match="not exactly paired"):
        evaluate_confirmation_gate(poisoned, unique, static, config)


def test_confirmation_gate_fails_a_resource_only_regression() -> None:
    config = load_orebro_spatial_confirmation_config(CONFIG)
    candidate = _arm("candidate", loss=40.0, latency=1_500, charge=3.0, listen=101)
    unique = _arm(config["primary_reference"], loss=40.0, latency=60_000, charge=100.0, listen=100)
    static = _arm(config["coverage_reference"], loss=100.0, latency=2_000, charge=4.0, listen=102)
    gate = evaluate_confirmation_gate(candidate, unique, static, config)
    assert gate["unique_timer_checks"]["componentwise_proxy_dominance"] is False
    assert gate["all_checks_pass"] is False


def test_confirmation_default_is_nonwriting_and_does_not_open_test(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location("orebro_confirmation_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "load_orebro_3dsen",
        lambda *_args, **_kwargs: pytest.fail("dry run opened held-condition test data"),
    )
    monkeypatch.setattr(
        module,
        "_exclusive_json",
        lambda *_args, **_kwargs: pytest.fail("dry run attempted to publish output"),
    )
    assert module.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["opens_test_experiments"] is False
    assert payload["refit_if_actual"] is False
    assert payload["test_experiments_if_actual"] == [4, 10]


def test_confirmation_implementation_contains_no_fit_or_selection_call() -> None:
    source = (
        ROOT / "src/autorole/data/orebro_release_spatial_contention_confirmation.py"
    ).read_text(encoding="utf-8")
    assert "fit_zero_false_threshold" not in source
    assert "_greedy_static_nodes" not in source
    assert "allow_test=True" not in source
