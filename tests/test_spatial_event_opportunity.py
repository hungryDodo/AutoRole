from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_opportunity import (
    ALL_ARMS,
    LEGAL_ARMS,
    _arm_actions,
    _one_byte_bid_scores,
    _summarize_gate,
    run_spatial_event_opportunity,
)
from autorole.data.spatial_event_task import generate_event_plan, prepare_spatial_source
from autorole.data.types import SensorGraphData, SplitInfo


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_spatial/spatial_event_opportunity_pilot_v2.json"


def _config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def _data() -> SensorGraphData:
    steps, nodes = 200, 12
    time = np.arange(steps, dtype=np.float64)[:, None]
    node = np.arange(nodes, dtype=np.float64)[None, :]
    values = (
        18.0 + 0.4 * np.sin(time / 4.0 + node / 6.0)
        + 0.15 * np.cos(time / 13.0 - node / 5.0)
        + 0.015 * node
    )[..., None].astype(np.float32)
    coords = np.asarray(
        [(9.0 * x, 7.0 * y) for y in range(3) for x in range(4)], dtype=np.float32
    )
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(steps),
        node_ids=[f"n{index}" for index in range(nodes)],
        channel_names=["temperature"],
        coords=coords,
        split=SplitInfo(np.arange(96), np.arange(96, 168), np.arange(168, 200)),
    )


def _prepared():
    config = _config()
    return prepare_spatial_source(
        _data(), "fixture", "temperature", config["preprocessing"],
        resample_seed=config["event_process"]["background_resample_seed"],
        native_change_threshold=config["native_change_diagnostic"][
            "threshold_abs_standardized_innovation"
        ],
    )


def _fixture_config() -> dict:
    config = copy.deepcopy(_config())
    config["sources"] = {"fixture": {"channel": "temperature"}}
    return config


def test_full_opportunity_matrix_is_complete_matched_and_finite() -> None:
    source = _prepared()
    result = run_spatial_event_opportunity({"fixture": source}, _fixture_config())

    assert result["test_partition_used"] is False
    assert result["development_only"] is True
    assert len(result["cases"]) == 560
    assert result["gate"]["case_count"] == 80
    assert set(result["gate"]["source_gates"]) == {"fixture"}
    grouped: dict[tuple, list[dict]] = {}
    for row in result["cases"]:
        key = tuple(row[name] for name in (
            "source_id", "density", "budget_id", "background", "amplitude_sigma", "event_seed"
        ))
        grouped.setdefault(key, []).append(row)
        assert np.isfinite(row["mean_loss"])
        assert row["active_target_steps"] > 0
        assert 0.0 <= row["action_change_rate"] <= 1.0
        assert row["mean_reporter_dwell_steps"] >= 1.0
    for rows in grouped.values():
        assert {row["arm"] for row in rows} == set(ALL_ARMS)
        legal_work = [row["work"] for row in rows if row["arm"] in LEGAL_ARMS]
        numeric = {
            tuple(work[name] for name in (
                "low_rate_sensing_attempts", "bid_payload_bytes", "rich_sensing_actions"
            ))
            for work in legal_work
        }
        assert len(numeric) == 1
        assert all(row["work"] is None for row in rows if row["arm"] not in LEGAL_ARMS)


def test_reserved_test_values_cannot_change_any_opportunity_result() -> None:
    config = _fixture_config()
    data = _data()
    original = _prepared()
    poisoned_values = data.x.copy()
    poisoned_mask = data.mask.copy()
    poisoned_values[data.split.test] = -9.0e8
    poisoned_mask[data.split.test, 1::2] = 0.0
    poisoned = prepare_spatial_source(
        replace(data, x=poisoned_values, mask=poisoned_mask),
        "fixture", "temperature", config["preprocessing"],
        resample_seed=config["event_process"]["background_resample_seed"],
        native_change_threshold=config["native_change_diagnostic"][
            "threshold_abs_standardized_innovation"
        ],
    )

    assert run_spatial_event_opportunity(
        {"fixture": original}, config
    ) == run_spatial_event_opportunity({"fixture": poisoned}, config)


def test_legal_decision_prefix_is_invariant_to_target_step_poison() -> None:
    source = _prepared()
    config = _fixture_config()
    plan = generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m, 4.0,
        config["event_process"], seed=91,
    )
    roster = np.arange(len(source.coords_xy), dtype=np.int64)
    static = roster[:4]
    wrong = source.coords_xy[::-1].copy()
    target_cut = 20
    changed_signal = plan.signal.copy()
    original_oracle = _arm_actions(
        "illegal_target_oracle", source.native_background, source.availability,
        plan, roster, source.coords_xy, wrong, 4, static,
    )
    replacement_node = next(node for node in roster if node not in original_oracle[target_cut])
    changed_signal[target_cut + 1] = 0.0
    changed_signal[target_cut + 1, replacement_node] = 100.0
    poisoned = replace(plan, signal=changed_signal)

    for arm in LEGAL_ARMS + ("privileged_current_signal",):
        original = _arm_actions(
            arm, source.native_background, source.availability, plan, roster,
            source.coords_xy, wrong, 4, static,
        )
        changed = _arm_actions(
            arm, source.native_background, source.availability, poisoned, roster,
            source.coords_xy, wrong, 4, static,
        )
        assert np.array_equal(original[: target_cut + 1], changed[: target_cut + 1])
    changed_oracle = _arm_actions(
        "illegal_target_oracle", source.native_background, source.availability,
        poisoned, roster, source.coords_xy, wrong, 4, static,
    )
    assert replacement_node in changed_oracle[target_cut]
    assert not np.array_equal(original_oracle[target_cut], changed_oracle[target_cut])


def test_legal_bid_scores_are_exactly_one_byte_with_reserved_unavailable_code() -> None:
    observations = np.asarray([[-12.0, -1.01, 0.0, 4.0, 12.0]])
    availability = np.asarray([[True, True, False, True, True]])
    scores = _one_byte_bid_scores(observations, availability)

    assert scores.shape == observations.shape
    assert scores[0, 0] == 10.0
    assert scores[0, 4] == 10.0
    assert np.isnan(scores[0, 2])
    assert abs(scores[0, 1] - 1.01) <= 10.0 / 254.0
    assert abs(scores[0, 3] - 4.0) <= 10.0 / 254.0


def _gate_case(source: str, background: str, losses: dict[str, float]) -> list[dict]:
    return [
        {
            "source_id": source, "density": "native_full", "budget_id": "fixed_k_4",
            "background": background, "amplitude_sigma": 4.0, "event_seed": 17, "arm": arm,
            "mean_loss": losses[arm],
        }
        for arm in ALL_ARMS
    ]


def test_gate_can_promote_one_spatial_source_and_explicitly_reject_another() -> None:
    good = {
        "train_mass_static": 0.80, "round_robin": 0.90, "local_direct": 0.65,
        "spatial_tracker": 0.60, "wrong_coordinate_tracker": 0.70,
        "privileged_current_signal": 0.55, "illegal_target_oracle": 0.40,
    }
    unsuitable = {
        "train_mass_static": 0.80, "round_robin": 0.90, "local_direct": 0.82,
        "spatial_tracker": 0.81, "wrong_coordinate_tracker": 0.80,
        "privileged_current_signal": 0.78, "illegal_target_oracle": 0.75,
    }
    local_only = {
        "train_mass_static": 0.80, "round_robin": 0.90, "local_direct": 0.60,
        "spatial_tracker": 0.77, "wrong_coordinate_tracker": 0.85,
        "privileged_current_signal": 0.55, "illegal_target_oracle": 0.40,
    }
    cases = []
    for background in ("native_validation", "train_resampled"):
        cases += _gate_case("useful", background, good)
        cases += _gate_case("local_only", background, local_only)
        cases += _gate_case("control", background, unsuitable)
    result = _summarize_gate(cases, _config()["gate"])

    assert result["decision"] == "GO_PAID_FINITE_HOP_SPATIAL_VALUE_PILOT_SOURCE_SCOPED"
    assert result["spatial_sources"] == ["useful"]
    assert result["local_only_sources"] == ["local_only"]
    assert result["rejected_sources"] == ["control"]
    assert result["source_gates"]["useful"]["legal_gain_passes"] == 2
    assert result["source_gates"]["control"]["decision"] == "REJECT_SOURCE"
    assert result["source_gates"]["local_only"]["tracker_meets_legal_gain_gate"] is False


def test_gate_fails_closed_when_an_arm_is_missing() -> None:
    losses = {arm: 0.5 for arm in ALL_ARMS}
    rows = _gate_case("fixture", "native_validation", losses)[:-1]
    with pytest.raises(ValueError, match="lacks an arm"):
        _summarize_gate(rows, _config()["gate"])


def test_cli_dry_run_validates_without_reading_data_or_writing_output(tmp_path: Path) -> None:
    before = (
        OUTPUT.exists(), OUTPUT.stat().st_size if OUTPUT.exists() else None,
        OUTPUT.stat().st_mtime_ns if OUTPUT.exists() else None,
    )
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_opportunity.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    manifest = json.loads(completed.stdout)
    after = (
        OUTPUT.exists(), OUTPUT.stat().st_size if OUTPUT.exists() else None,
        OUTPUT.stat().st_mtime_ns if OUTPUT.exists() else None,
    )

    assert manifest == {
        "case_rows": 1120, "ready": True, "scientific_run": False,
        "simulator_or_hardware_used": False,
        "sources": ["freiburg_weather", "intel_lab"],
        "test_partition_used": False, "writes_output": False,
    }
    assert after == before

    changed = _config()
    changed["split"]["test_partition_used"] = True
    changed_path = tmp_path / "changed.yaml"
    changed_path.write_text(yaml.safe_dump(changed))
    rejected = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_opportunity.py", "--config", str(changed_path)],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    assert rejected.returncode != 0
    assert "split boundary changed" in rejected.stderr
