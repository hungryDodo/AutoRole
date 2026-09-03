from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from autorole.data.orebro_release_contention_diagnostic import (
    _binary_query_block,
    _legacy_rows,
    _priority_colors,
    _restart_backoff_block,
    contention_root_cause,
    sift_probabilities,
)
from autorole.data.orebro_release_contention_diagnostic_config import (
    load_orebro_contention_diagnostic_config,
    load_orebro_contention_diagnostic_config_text,
)
from autorole.data.orebro_release_contention_diagnostic_evaluation import (
    assert_exact_pairing,
    compare_arms,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/orebro_release_contention_prior_art_diagnostic.yaml"
RUNNER = ROOT / "scripts/data/run_orebro_release_contention_diagnostic.py"


def _case(nodes: tuple[int, ...], *, experiment: int = 4, start: int = 20) -> dict[str, object]:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    scores = np.zeros((1, 27), dtype=np.float64)
    scores[0, list(nodes)] = float(config["parent"]["candidate_threshold"]) * 2.0
    scores.setflags(write=False)
    return {
        "experiment_id": experiment,
        "monitoring_start_block": start,
        "scores": scores,
        "feature_trace_sha256": "a" * 64,
    }


def _mechanism(config: dict[str, object], identity: str) -> dict[str, object]:
    return next(item for item in config["mechanisms"] if item["identity"] == identity)


def _arm(identity: str, *, payload: int, tx: int, listen: int) -> dict[str, object]:
    return {
        "identity": identity,
        "case_rows": [
            {
                "experiment_id": 4,
                "monitoring_start_block": 10,
                "network_seed": 1301,
                "feature_trace_sha256": "a" * 64,
            }
        ],
        "aggregate": {
            "mean_decision_loss_s": 30.0,
            "false_alarm_rate": 0.0,
            "miss_rate": 0.0,
            "attempted_payload_bytes": payload,
            "total_tx_frame_bytes": tx,
            "total_listen_slots": listen,
            "maximum_completion_latency_us": 1_000,
            "ack_rx_frame_bytes": 4,
            "datasheet_radio_charge_nC": float(tx + listen),
        },
    }


def test_config_freezes_parallel_roster_consumed_boundary_and_research_basis() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    assert len(config["mechanisms"]) == 10
    assert config["split"]["all_source_experiments_are_consumed"] is True
    assert config["decision"]["diagnostic_only"] is True
    assert config["boundaries"]["datasheet_current_is_only_a_transparent_proxy"] is True
    assert config["research_basis"][0]["url"].endswith("MIT-LCS-TR-894.pdf")
    changed = CONFIG.read_text(encoding="utf-8").replace("window_slots: 32", "window_slots: 31")
    with pytest.raises(ValueError, match="mechanism parameters changed"):
        load_orebro_contention_diagnostic_config_text(changed)


def test_literal_sift_probability_is_normalized_and_strictly_increasing() -> None:
    probabilities = sift_probabilities(32, 0.8)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-15)
    assert all(left < right for left, right in zip(probabilities, probabilities[1:]))
    assert probabilities[0] == pytest.approx((1 - 0.8) * 0.8**31 / (1 - 0.8**32))


def test_compact_unique_slots_are_collision_free_and_stop_after_one_report() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    spec = _mechanism(config, "compact_unique_node_id_w27")
    rows = _legacy_rows([_case((0, 8))], spec, config, [], (1301,))
    assert len(rows) == 1
    assert rows[0]["attempted_reports"] == 1
    assert rows[0]["delivered_reports"] == 1
    assert rows[0]["collision_slots"] == 0
    assert rows[0]["completion_latency_us"] == 500


def test_sift_is_keyed_by_node_and_independent_of_iteration_order() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    spec = _mechanism(config, "sift_literal_w32_alpha0.8_r8")
    kwargs = {
        "seed": 1301,
        "experiment_id": 10,
        "monitoring_start": 10,
        "absolute_block": 20,
    }
    forward = _restart_backoff_block((8, 13, 15, 16, 17, 24, 25, 26), spec, config, **kwargs)
    reverse = _restart_backoff_block((26, 25, 24, 17, 16, 15, 13, 8), spec, config, **kwargs)
    assert forward == reverse
    assert forward.contention_rounds <= 8


def test_binary_query_tree_terminates_and_explicitly_charges_feedback() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    spec = _mechanism(config, "public_id_binary_query_tree")
    outcome = _binary_query_block((0, 1, 2, 3), spec, config)
    assert outcome.delivered is True
    assert outcome.collision_slots > 0
    assert outcome.feedback_tx_frame_bytes > 0
    assert outcome.feedback_rx_frame_bytes == outcome.feedback_tx_frame_bytes * 4


def test_train_frequency_priority_uses_only_first_crossing_rows() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    threshold = float(config["parent"]["candidate_threshold"])
    first = _case((3,))
    second = copy.deepcopy(first)
    second_scores = np.vstack(
        [second["scores"], np.full((1, 27), threshold * 100.0, dtype=np.float64)]
    )
    first_order = _priority_colors([first], threshold)
    second_order = _priority_colors([{**second, "scores": second_scores}], threshold)
    assert first_order == second_order
    assert first_order[3] == 0


def test_root_cause_reports_event_conditioned_same_slot_collision() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    result = contention_root_cause([_case((0, 8)), _case((7, 8), experiment=10)], config)
    assert result["case_count"] == 2
    assert result["earliest_slot_collision_count"] == 1
    assert result["rows"][0]["earliest_slot_nodes"] == [0, 8]
    assert result["rows"][1]["earliest_slot_collision"] is False
    assert "does not determine" in result["diagnosis"]


def test_parallel_comparison_rejects_unpaired_rows_and_uses_whole_arm_axes() -> None:
    config = load_orebro_contention_diagnostic_config(CONFIG)
    frozen = _arm("frozen_nominal_grid_k4_phase1", payload=2, tx=20, listen=20)
    control = _arm("compact_unique_node_id_w27", payload=1, tx=10, listen=10)
    static = _arm("fixed_train_static_k4", payload=2, tx=20, listen=20)
    assert_exact_pairing([frozen, control, static])
    comparison = compare_arms([frozen, control, static], config)
    assert comparison["decision"] == "PRIOR_ART_CONTROL_DOMINATES_FIXED_GRID_CLOSE_ROUTE"
    poisoned = copy.deepcopy(control)
    poisoned["case_rows"][0]["network_seed"] = 999
    with pytest.raises(ValueError, match="not exactly paired"):
        assert_exact_pairing([frozen, poisoned])


def test_runner_default_is_nonwriting_and_does_not_open_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location("orebro_contention_diagnostic_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "load_orebro_3dsen",
        lambda *_args, **_kwargs: pytest.fail("dry run opened Örebro source data"),
    )
    monkeypatch.setattr(
        module,
        "_exclusive_json",
        lambda *_args, **_kwargs: pytest.fail("dry run attempted publication"),
    )
    assert module.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["opens_source_data"] is False
    assert payload["mechanisms_evaluated_in_one_paired_matrix"] == 10


def test_runner_captures_repository_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "from autorole.data.orebro_3dsen import"
    )
