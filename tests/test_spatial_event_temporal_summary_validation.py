from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_reporter_lease import _cell_assets
from autorole.data.spatial_event_task import (
    PreparedSpatialSource,
    generate_event_plan,
)
from autorole.data.spatial_event_temporal_evidence import fit_temporal_evidence_models
from autorole.data.spatial_event_temporal_summary_validation import (
    causal_node_lag_codes,
    run_temporal_summary_validation,
)
from autorole.data.spatial_event_temporal_summary_validation_config import (
    ARMS,
    CELLS,
    PHASES,
    PROFILES,
    VALIDATION_SEEDS,
    validate_temporal_summary_validation_config,
)
from autorole.data.spatial_event_temporal_summary_validation_gate import (
    evaluate_temporal_summary_validation,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_temporal_summary_validation.yaml"
BASE_PATH = ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
TASK_PATH = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_spatial/spatial_event_temporal_summary_validation_v1.json"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
BASE = yaml.safe_load(BASE_PATH.read_text())
TASK = yaml.safe_load(TASK_PATH.read_text())


def _source() -> PreparedSpatialSource:
    nodes, steps = 41, 48
    rng = np.random.default_rng(10)
    coords = rng.normal(size=(nodes, 2)) * 20.0
    background = rng.normal(scale=0.35, size=(steps, nodes))
    availability = np.ones((steps, nodes), dtype=bool)
    availability[::11, ::7] = False
    background[~availability] = 0.0
    return PreparedSpatialSource(
        source_id="freiburg_weather",
        channel="Ta_deg_C",
        node_ids=tuple(f"node-{node}" for node in range(nodes)),
        source_node_indices=tuple(range(nodes)),
        coords_xy=coords,
        native_background=background,
        resampled_background=background.copy(),
        availability=availability,
        train_pair_availability_rate=np.mean(availability, axis=0),
        train_innovation_pools=tuple(
            np.asarray((-0.5, 0.0, 0.5), dtype=np.float64) for _ in range(nodes)
        ),
        validation_steps=np.arange(steps),
        sigma_m=12.0,
        calibration={"fixture": True},
        native_change={"admission_eligible": False},
    )


def _parents(source: PreparedSpatialSource) -> tuple[dict, dict]:
    event = TASK["event_process"]
    fit_plans = tuple(
        generate_event_plan(
            source.coords_xy,
            len(source.native_background),
            source.sigma_m,
            float(BASE["pilot_matrix"]["amplitude_sigma"]),
            event,
            seed=int(seed),
        )
        for seed in event["fit_seeds"]
    )
    model_rows = {}
    for density, budget, expected_k in CELLS:
        roster, *_ = _cell_assets(
            source,
            BASE,
            TASK,
            {"density": density, "budget_id": budget, "expected_k": expected_k},
            fit_plans,
        )
        models = fit_temporal_evidence_models(
            source.resampled_background[:, roster], source.availability[:, roster]
        )
        model_rows[f"{density}:{budget}"] = [model.summary() for model in models]
    summary = {
        "schema": "autorole.spatial-event-temporal-summary-fit-result.v1",
        "decision": "OPEN_CONSUMED_VALIDATION_TEMPORAL_SUMMARY_WITHOUT_REFIT",
        "selected_system_candidate": "ewma_a3_4:temporal_spatial_moment_tree_cadence8",
        "config_file_sha256": CONFIG["parents"]["summary_config"]["sha256"],
        "native_validation_values_used": False,
        "validation_event_seeds_used": False,
        "test_partition_used": False,
    }
    temporal = {
        "schema": "autorole.spatial-event-temporal-evidence-fit-result.v1",
        "config_file_sha256": (
            "79beee4e14eb984d684b1bd5a3415a6e964a2f79827b4d731c9437d42533db7a"
        ),
        "native_validation_values_used": False,
        "validation_event_seeds_used": False,
        "test_partition_used": False,
        "model_rows": model_rows,
    }
    return summary, temporal


@pytest.fixture(scope="module")
def matrix() -> dict:
    source = _source()
    summary, temporal = _parents(source)
    return run_temporal_summary_validation(source, CONFIG, BASE, TASK, summary, temporal)


def test_config_freezes_primary_diagnostics_pairing_and_no_refit() -> None:
    value = validate_temporal_summary_validation_config(CONFIG)
    assert value["parallel_arms"]["primary"] == ARMS[4]
    assert value["validation_matrix"]["expected_case_groups"] == 240
    assert value["validation_matrix"]["expected_arm_rows"] == 240 * len(ARMS)
    assert value["validation_matrix"]["refit_or_reselection_permitted"] is False
    assert value["boundaries"]["fresh_confirmatory_evidence"] is False
    changed = copy.deepcopy(value)
    changed["parallel_arms"]["roster"] = changed["parallel_arms"]["roster"][:-1]
    with pytest.raises(ValueError, match="arm roster"):
        validate_temporal_summary_validation_config(changed)
    changed = copy.deepcopy(value)
    changed["gate"]["minimum_mean_task_gain_vs_whole_raw_reference"] = 0.0
    with pytest.raises(ValueError, match="gate"):
        validate_temporal_summary_validation_config(changed)
    changed = copy.deepcopy(value)
    changed["parents"]["summary_result"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="parent"):
        validate_temporal_summary_validation_config(changed)


def test_causal_node_lag_never_wraps_or_reads_future() -> None:
    codes = np.arange(24, dtype=np.uint8).reshape(6, 4)
    delayed = causal_node_lag_codes(codes, (1, 2, 3, 4))
    assert np.all(delayed[:1, 0] == 255)
    assert np.array_equal(delayed[1:, 0], codes[:-1, 0])
    assert np.all(delayed[:3, 2] == 255)
    assert np.array_equal(delayed[3:, 2], codes[:-3, 2])
    poisoned = codes.copy()
    poisoned[-1] = 250
    assert np.array_equal(
        causal_node_lag_codes(poisoned, (1, 2, 3, 4))[:-1], delayed[:-1]
    )


def test_matrix_runs_all_mechanisms_on_every_paired_case(matrix: dict) -> None:
    assert matrix["arm_row_count"] == 2160
    assert matrix["case_group_count"] == 240
    assert matrix["parallel_arm_count"] == len(ARMS)
    assert matrix["refit_or_reselection_used"] is False
    assert matrix["native_validation_values_used"] is True
    assert matrix["test_partition_used"] is False
    grouped: dict[tuple, set[str]] = {}
    for row in matrix["arm_rows"]:
        key = (
            row["transport_profile"], row["phase_offset"], row["density"],
            row["budget_id"], row["event_seed"],
        )
        grouped.setdefault(key, set()).add(row["arm"])
    assert len(grouped) == 240
    assert all(arms == set(ARMS) for arms in grouped.values())
    assert {key[0] for key in grouped} == set(PROFILES)
    assert {key[1] for key in grouped} == set(PHASES)
    assert {key[4] for key in grouped} == set(VALIDATION_SEEDS)
    assert len(matrix["gate"]["comparisons"]) == 240


def _gate_rows(*, stress_gain: float = 0.20, wrong_loss: float = 0.90) -> list[dict]:
    rows = []
    for profile in PROFILES:
        for phase in PHASES:
            for density, budget, _ in CELLS:
                for seed in VALIDATION_SEEDS:
                    raw_loss = 1.0
                    primary_loss = raw_loss * (1.0 - (0.20 if profile == "no_loss" else stress_gain))
                    losses = {
                        "static_fit": 1.1,
                        "round_robin": 1.2,
                        "raw_spatial_moment_cadence8": raw_loss,
                        "raw_exact_topk_cadence8": 1.02,
                        "primary_ewma_a3_4_spatial_moment_cadence8": primary_loss,
                        "diagnostic_ewma_a3_4_exact_topk_cadence8": primary_loss * 0.95,
                        "diagnostic_fir_mean_w4_spatial_moment_cadence8": primary_loss * 1.05,
                        "control_wrong_coordinate_ewma_a3_4_moment_cadence8": wrong_loss,
                        "control_causal_node_lag_ewma_a3_4_moment_cadence8": 0.86,
                    }
                    for arm in ARMS:
                        frames = 80 if arm == ARMS[4] else 100
                        listen = 80 if arm == ARMS[4] else 100
                        rows.append({
                            "transport_profile": profile,
                            "phase_offset": phase,
                            "density": density,
                            "budget_id": budget,
                            "event_seed": seed,
                            "arm": arm,
                            "mean_loss": losses[arm],
                            "active_target_steps": 16,
                            "work": {
                                "low_rate_sensing_attempts": 100,
                                "tx_frame_bytes": frames // 2,
                                "rx_frame_bytes": frames - frames // 2,
                                "scheduled_receive_window_us": listen,
                            },
                            "low_rate_sensing_realized": 95,
                            "assignment_failures": 0,
                        })
    return rows


def test_gate_uses_whole_raw_arm_and_reports_all_root_cause_axes() -> None:
    gate = evaluate_temporal_summary_validation(_gate_rows(), CONFIG)
    assert gate["passed"] is True
    assert gate["decision"] == "GO_DEFINE_FRESH_FREIBURG_TEMPORAL_DEPLOYMENT_BOUNDARY"
    assert gate["passing_phases"] == 8
    assert gate["passing_seeds"] == 5
    assert gate["passing_cells"] == 3
    assert gate["profile_summaries"]["no_loss"]["mean_task_gain"] == pytest.approx(0.2)
    assert gate["profile_summaries"]["no_loss"]["pooled_frame_reduction"] == pytest.approx(0.2)
    assert len(gate["root_cause"]["phase_rows"]) == 8
    assert len(gate["root_cause"]["seed_rows"]) == 5
    assert len(gate["root_cause"]["cell_rows"]) == 3
    assert gate["post_outcome_diagnostic_promotion_permitted"] is False


def test_gate_distinguishes_spatial_and_stress_failures_and_rejects_bad_rosters() -> None:
    spatial = evaluate_temporal_summary_validation(_gate_rows(wrong_loss=0.82), CONFIG)
    assert spatial["no_loss_task_passed"] is True
    assert spatial["spatial_controls_passed"] is False
    assert spatial["decision"] == "RETAIN_TEMPORAL_CONTROLLER_DROP_SPATIAL_CLAIM"
    stress = evaluate_temporal_summary_validation(_gate_rows(stress_gain=0.01), CONFIG)
    assert stress["no_loss_task_passed"] is True
    assert stress["stress_passed"] is False
    assert stress["decision"] == "REWORK_LOSS_ROBUST_SUMMARY_WITHOUT_VALIDATION_RESELECTION"
    missing = _gate_rows()[:-1]
    with pytest.raises(ValueError, match="frozen parallel arm"):
        evaluate_temporal_summary_validation(missing, CONFIG)
    mismatched = _gate_rows()
    mismatched[0]["active_target_steps"] = 15
    with pytest.raises(ValueError, match="denominators"):
        evaluate_temporal_summary_validation(mismatched, CONFIG)


def test_runner_dry_run_exposes_parallel_matrix_without_writing() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_temporal_summary_validation.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["scientific_run"] is False and payload["writes_output"] is False
    assert payload["case_groups"] == 240 and payload["arm_rows"] == 2160
    assert payload["parallel_arms"] == CONFIG["parallel_arms"]["roster"]
    assert payload["profiles"] == list(PROFILES)
    assert payload["native_validation_values_used"] is False
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
