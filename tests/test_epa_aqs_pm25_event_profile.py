from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import autorole.data.epa_aqs_pm25_event_profile as profile_module
import autorole.data.epa_aqs_pm25_causal_acquisition_metrics as acquisition_metrics
import autorole.data.epa_aqs_pm25_priority_access_experiment as priority_module
import autorole.data.epa_aqs_pm25_sentinel_factorial as sentinel_module
import autorole.data.epa_aqs_pm25_tplus2_task_loss_factorial_metrics as task_loss_metrics
from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import (
    CANDIDATE_LABELS,
    LABELS,
    average_precision,
    change_label,
    evaluate_event_profile,
    fit_change_calibration,
    load_event_profile_config,
    qualifier_label,
    select_sentinel_pair,
    who_rolling_label,
)


@pytest.mark.parametrize("event,valid,expected", [
    ([], [], ()),
    ([False], [True], ()),
    ([True], [True], ((0, 1),)),
    ([True], [False], ()),
    ([True, True], [True, True], ((0, 2),)),
    ([False, True], [True, True], ((1, 2),)),
    ([True, False, True], [True, True, True], ((0, 1), (2, 3))),
    ([True, True, True], [True, False, True], ((0, 1), (2, 3))),
    ([True, True, False], [False, True, True], ((1, 2),)),
])
def test_event_runs_preserve_empty_terminal_and_invalid_gap_boundaries(
    event, valid, expected,
) -> None:
    for module in (profile_module, sentinel_module, priority_module):
        assert module._runs(np.asarray(event, dtype=bool), np.asarray(valid, dtype=bool)) == expected
    for module in (acquisition_metrics, task_loss_metrics):
        assert module._episode_runs(np.asarray(event, dtype=bool), np.asarray(valid, dtype=bool)) == expected


def test_event_experiments_share_one_episode_segmentation() -> None:
    assert sentinel_module._runs is profile_module._runs
    assert priority_module._runs is profile_module._runs
    assert acquisition_metrics._episode_runs is profile_module._runs
    assert task_loss_metrics._episode_runs is profile_module._runs


def _trace(deployment: str, year: int, *, seed: int) -> EPAAQSFieldTrace:
    hours, nodes = 8760, 4
    rng = np.random.default_rng(seed)
    time = np.arange(hours)
    common = 1.2 * np.sin(2 * np.pi * time / 24) + 0.7 * np.sin(2 * np.pi * time / 168)
    values = np.column_stack([
        8.0 + common * (1 + 0.08 * node) + rng.normal(0, 0.28, hours)
        for node in range(nodes)
    ])
    for start in range(72, hours - 48, 240):
        values[start:start + 32, :3] += 10.0 + 0.3 * np.arange(32)[:, None]
    for start in range(36, hours - 4, 97):
        values[start, 1:4] += np.asarray([4.5, 6.0, 7.5])
    observed = np.ones((hours, nodes), dtype=np.bool_)
    qualifiers = np.full((hours, nodes), "", dtype="<U8")
    qualifiers[400:430, 0] = "IT"
    coordinates = np.column_stack((
        np.linspace(39.0, 39.3, nodes), np.linspace(-75.3, -75.0, nodes)
    ))
    for array in (values, observed, qualifiers, coordinates):
        array.setflags(write=False)
    timestamps = tuple(
        datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    return EPAAQSFieldTrace(
        deployment, year, timestamps,
        tuple(f"{deployment}-{index}" for index in range(nodes)), coordinates,
        values, observed, qualifiers, {"held_values_opened": False},
    )


def _traces() -> dict[tuple[str, int], EPAAQSFieldTrace]:
    return {
        ("philadelphia", 2021): _trace("philadelphia", 2021, seed=1),
        ("philadelphia", 2022): _trace("philadelphia", 2022, seed=2),
        ("philadelphia", 2023): _trace("philadelphia", 2023, seed=3),
        ("chicago", 2022): _trace("chicago", 2022, seed=4),
        ("chicago", 2023): _trace("chicago", 2023, seed=5),
        ("minneapolis", 2022): _trace("minneapolis", 2022, seed=6),
        ("minneapolis", 2023): _trace("minneapolis", 2023, seed=7),
    }


def test_config_freezes_task_profile_and_parent_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hashed = []
    original = profile_module.sha256_path
    monkeypatch.setattr(
        profile_module, "sha256_path",
        lambda path: hashed.append(Path(path)) or original(path),
    )
    config = load_event_profile_config()
    assert tuple(config["decision"]["candidate_labels"]) == CANDIDATE_LABELS
    assert tuple(config["labels"]) == LABELS
    assert config["source"]["held_values_opened"] is False
    assert config["boundaries"]["qualifier_is_not_primary_event_ground_truth"] is True
    assert hashed == [profile_module.DEVELOPMENT_BOUNDARY]
    source = Path(
        "configs/tasks/epa_aqs_pm25_pollution_event_profile.yaml"
    ).read_text(encoding="utf-8")
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("threshold_ug_m3: 15.0", "threshold_ug_m3: 15.1"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_event_profile_config(poison)


def test_average_precision_is_tie_invariant_and_rejects_empty_classes() -> None:
    labels = np.asarray([True, False, True, False])
    scores = np.asarray([1.0, 1.0, 0.0, 0.0])
    valid = np.ones(4, dtype=np.bool_)
    assert average_precision(labels, scores, valid) == pytest.approx(0.5)
    assert average_precision(labels[::-1], scores, valid) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive and negative"):
        average_precision(np.zeros(4, dtype=np.bool_), scores, valid)


def test_who_label_uses_trailing_24h_and_minimum_18_observations() -> None:
    trace = _trace("chicago", 2023, seed=9)
    values = trace.values.copy()
    observed = trace.observed.copy()
    values[:24, :2] = 30.0
    observed[:6, 0] = False
    observed[:7, 1] = False
    values[~observed] = np.nan
    values.setflags(write=False)
    observed.setflags(write=False)
    changed = replace(trace, values=values, observed=observed)
    label = who_rolling_label(
        changed, threshold=15.0, window=24, minimum_observed=18, minimum_nodes=2
    )
    assert label.node_valid[23, 0]
    assert not label.node_valid[23, 1]
    assert not label.field_event[23]
    assert not label.field_valid[:23].any()


def test_change_thresholds_are_fit_only_and_current_local() -> None:
    fit = _trace("chicago", 2022, seed=10)
    evaluation = _trace("chicago", 2023, seed=11)
    calibration = fit_change_calibration(fit, ridge=1e-6, quantile=0.95)
    baseline = change_label(evaluation, calibration, minimum_nodes=2)
    fit_values = fit.values.copy()
    fit_values[100, 0] += 1000
    fit_values.setflags(write=False)
    changed_fit = replace(fit, values=fit_values)
    assert fit_change_calibration(changed_fit, ridge=1e-6, quantile=0.95).sha256 != calibration.sha256
    future = evaluation.values.copy()
    future[501] += 500
    future.setflags(write=False)
    changed_evaluation = replace(evaluation, values=future)
    changed = change_label(changed_evaluation, calibration, minimum_nodes=2)
    assert np.array_equal(baseline.field_event[:501], changed.field_event[:501])
    assert np.array_equal(baseline.severity[:501], changed.severity[:501], equal_nan=True)


def test_sentinel_pair_is_fit_selected_and_qualifier_stays_evaluator_only() -> None:
    trace = _trace("philadelphia", 2022, seed=12)
    calibration = fit_change_calibration(trace, ridge=1e-6, quantile=0.95)
    change = change_label(trace, calibration, minimum_nodes=2)
    pair, metric = select_sentinel_pair(change)
    assert len(pair) == len(set(pair)) == 2
    assert 0 < metric <= 1
    qualifier = qualifier_label(trace)
    assert int(qualifier.field_event.sum()) == 30
    assert np.all(qualifier.extent[400:430] == 1)


def test_full_profile_pairs_all_fields_and_never_opens_held_year() -> None:
    result = evaluate_event_profile(_traces(), load_event_profile_config())
    assert set(result["fields"]) == {
        "philadelphia_selection_2022",
        "philadelphia_temporal_replication_2023",
        "chicago_cross_geometry_replication_2023",
        "minneapolis_cross_geometry_replication_2023",
    }
    assert all(set(row) == set(LABELS) for row in result["fields"].values())
    assert result["checks"]["qualifier_evaluator_only"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert result["selected_task_label"] in (*CANDIDATE_LABELS, None)
    for field in result["fields"].values():
        assert "sentinel" not in field["official_event_qualifier"]
        assert field["official_event_qualifier"]["independent_episodes"] == 1


def test_cli_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    script = Path("scripts/data/run_epa_aqs_pm25_event_profile.py")
    absent = tmp_path / "absent-data-root"
    result = subprocess.run(
        [sys.executable, str(script), "--data-root", str(absent)],
        check=True, capture_output=True, text=True,
    )
    assert '"actual": false' in result.stdout
    assert '"opens_source": false' in result.stdout
    assert '"opens_parents": false' in result.stdout
    assert '"opens_held_2024": false' in result.stdout
    assert '"writes_output": false' in result.stdout
    assert not absent.exists()
