from datetime import datetime, timedelta, timezone
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility import load_predictive_utility_config
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model import features, fit_plan, replay
from autorole.data.epa_aqs_pm25_causal_acquisition_model import _acquired_score
from autorole.data.epa_aqs_pm25_tplus2_predictive_utility_metrics import metric_row, paired_month


def _fixture():
    steps, nodes = 8760, 5
    stamps = tuple(datetime(2023, 1, 1, 6, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(steps))
    values, observed = np.zeros((steps, nodes)), np.ones((steps, nodes), bool)
    qualifiers, coordinates = np.zeros((steps, nodes), "U1"), np.zeros((nodes, 2))
    severity, valid = np.zeros((steps, nodes)), np.ones((steps, nodes), bool)
    severity[::29] = 2.0
    field_valid, event, extent = np.ones(steps, bool), np.zeros(steps, bool), np.ones(steps, int) * 2
    event[::29] = True
    for item in (values, observed, qualifiers, coordinates, severity, valid, field_valid, event, extent):
        item.setflags(write=False)
    trace = EPAAQSFieldTrace("chicago", 2023, stamps, tuple(str(i) for i in range(nodes)), coordinates, values, observed, qualifiers, {})
    return trace, LabelData(severity, valid, field_valid, event, extent)


def test_history_is_past_only_and_phase_leases_preserve_exact_budget():
    trace, label = _fixture()
    plan = fit_plan(trace, label, (0, 1), -6)
    baseline = replay(trace, label, plan, "sentinel_history_pair_utility_ridge", -6, 0)
    assert baseline["work"]["attempted_senses"] == 35040
    assert baseline["pairs"][0] == tuple(plan["static_pair"])
    assert baseline["pairs"][-1] == tuple(plan["static_pair"])
    assert baseline["pairs"][1] == baseline["pairs"][2]
    changed = label.severity.copy(); changed[100:, 2:] += 1000; changed.setflags(write=False)
    poisoned = LabelData(changed, label.node_valid, label.field_valid, label.field_event, label.extent)
    assert baseline["pairs"] == replay(trace, poisoned, plan, "sentinel_history_pair_utility_ridge", -6, 0)["pairs"]


def test_config_is_canonical_and_calendar_ablation_has_no_sentinel_columns(tmp_path):
    config = load_predictive_utility_config()
    poison = tmp_path / "config.yaml"; poison.write_text("schema: changed\n", encoding="utf-8")
    with pytest.raises(ValueError): load_predictive_utility_config(poison)
    trace, label = _fixture()
    _, months, weekdays, hours = __import__("autorole.data.epa_aqs_pm25_tplus2_predictive_utility_model", fromlist=["local_clock"]).local_clock(trace, -6)
    assert features(label, (0, 1), months, weekdays, hours, calendar_only=True).shape[1] == 44
    assert config["task"]["attempted_senses_per_budgeted_arm"] == 35040


def test_legal_score_does_not_add_an_illegal_tminus2_requirement():
    _, label = _fixture()
    attempted = np.zeros_like(label.node_valid)
    attempted[9:11, :2] = True
    valid = label.node_valid.copy(); valid[8, :2] = False; valid.setflags(write=False)
    severity = label.severity.copy(); severity[10, :2] = 2.0; severity.setflags(write=False)
    changed = LabelData(severity, valid, label.field_valid, label.field_event, label.extent)
    assert _acquired_score(changed, attempted)[10] == 2.0


def test_episode_credit_is_onset_forward_and_bootstrap_seed_includes_phase():
    _, label = _fixture()
    event = np.zeros_like(label.field_event); event[10:13] = True; event.setflags(write=False)
    changed = LabelData(label.severity, label.node_valid, label.field_valid, event, label.extent)
    score = np.zeros(len(event)); score[9] = 2.0
    assert metric_row(changed, score, {}, (0, 2))["episodes"]["coverage_at_hours"]["0"] == 0
    payload = {"policy": "a", "months": tuple("2023-01" if i < 3000 else "2023-02" if i < 5000 else "2023-03" for i in range(len(event))), "score": score}
    control = {**payload, "policy": "b"}
    # Insufficient qualifying months is a frozen fail-closed condition.
    with pytest.raises(ValueError): paired_month("field", 0, payload, control, changed, 1, 10, 2)


def test_runner_refuses_noncanonical_config_without_opening_sources(tmp_path):
    bad = tmp_path / "bad.yaml"; bad.write_text("schema: bad\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "scripts/data/run_epa_aqs_pm25_tplus2_predictive_utility.py", "--config", str(bad)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "accepts only canonical config" in result.stderr
