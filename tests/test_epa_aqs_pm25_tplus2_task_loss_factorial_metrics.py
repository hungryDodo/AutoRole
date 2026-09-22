from __future__ import annotations

from copy import deepcopy
import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_event_profile import LabelData
from autorole.data.epa_aqs_pm25_tplus2_task_loss_factorial_metrics import (
    candidate_gate,
    decoder_only_gate,
    diagnostic_gate,
    metric_row,
    paired_month,
    select_candidate,
)


def _label(hours: int = 8760) -> LabelData:
    severity = np.zeros((hours, 4), dtype=np.float64)
    valid = np.ones_like(severity, dtype=np.bool_)
    event = np.zeros(hours, dtype=np.bool_)
    event[24::37] = True
    extent = event.astype(np.int64) * 2
    field_valid = np.ones(hours, dtype=np.bool_)
    for value in (severity, valid, event, extent, field_valid):
        value.setflags(write=False)
    return LabelData(severity, valid, field_valid, event, extent)


def _months(hours: int = 8760) -> tuple[str, ...]:
    return tuple(f"2023-{min(index // 730 + 1, 12):02d}" for index in range(hours))


def test_metric_threshold_is_decoder_specific_and_brier_is_explicit() -> None:
    label = _label()
    score = np.full(8760, 0.2)
    score[label.field_event] = 0.8
    probability = metric_row(label, score, {}, 0.5, probability_score=True)
    inherited = metric_row(label, score, {}, 1.0, probability_score=False)
    assert probability["event_state"]["threshold"] == 0.5
    assert probability["event_brier_loss"] is not None
    assert inherited["event_brier_loss"] is None
    assert probability["event_state"]["true_positives"] > 0
    assert inherited["event_state"]["true_positives"] == 0


def test_paired_month_is_deterministic_phase_scoped_and_fail_closed() -> None:
    label = _label()
    months = _months()
    left_score = np.zeros(8760); left_score[label.field_event] = 1.0
    left = {"policy": "left", "months": months, "score": left_score}
    right = {"policy": "right", "months": months, "score": np.zeros(8760)}
    first = paired_month(field="f", phase=0, left=left, right=right,
                         label=label, base_seed=7, samples=100)
    repeat = paired_month(field="f", phase=0, left=left, right=right,
                          label=label, base_seed=7, samples=100)
    other = paired_month(field="f", phase=1, left=left, right=right,
                         label=label, base_seed=7, samples=100)
    assert first == repeat
    assert first["seed"] != other["seed"]
    poisoned = dict(left, score=np.full(8760, np.nan))
    with pytest.raises(ValueError):
        paired_month(field="f", phase=0, left=poisoned, right=right,
                     label=label, base_seed=7, samples=10)


def _gate_fixture():
    fields = ("f",)
    candidate = "candidate"
    controls = ("control",)
    reference = "future"
    rows: dict[tuple[str, int, str], dict] = {}
    comparisons: dict[tuple[str, int, str, str], dict] = {}
    mechanisms: dict[tuple[str, int, str], dict] = {}
    for phase in (0, 1):
        base = {
            "onset": {"average_precision": 0.9, "false_alarm_rate": 0.0},
            "event_state": {"false_alarm_rate": 0.0},
            "episodes": {"coverage_at_hours": {key: 2 for key in ("0", "2", "3", "6")}},
            "work": {"attempted_senses": 35040},
            "action_sha256": "same",
        }
        rows[("f", phase, candidate)] = deepcopy(base)
        rows[("f", phase, "diagnostic")] = deepcopy(base)
        rows[("f", phase, "diagnostic")]["onset"]["average_precision"] = 0.95
        rows[("f", phase, "masked_static")] = deepcopy(base)
        rows[("f", phase, "control")] = deepcopy(base)
        rows[("f", phase, "control")]["onset"]["average_precision"] = 0.4
        rows[("f", phase, "raw_static")] = deepcopy(base)
        rows[("f", phase, "raw_static")]["onset"]["average_precision"] = 0.4
        rows[("f", phase, reference)] = deepcopy(base)
        rows[("f", phase, reference)]["onset"]["average_precision"] = 1.0
        good = {"paired_month_mean_ap_difference_bootstrap_95": [0.1, 0.2]}
        for left, right in ((candidate, "control"), ("diagnostic", candidate),
                            ("diagnostic", "control"),
                            ("masked_static", "raw_static")):
            comparisons[("f", phase, left, right)] = deepcopy(good)
        mechanisms[("f", phase, "selector")] = {"pass": True}
        mechanisms[("f", phase, "diagnostic_selector")] = {"pass": True}
    return fields, candidate, controls, reference, rows, comparisons, mechanisms


def test_candidate_diagnostic_and_decoder_gates_are_independent() -> None:
    fields, candidate, controls, reference, rows, comparisons, mechanisms = _gate_fixture()
    admitted = candidate_gate(
        candidate=candidate, fields=fields, controls=controls, reference=reference,
        rows=rows, comparisons=comparisons, mechanisms=mechanisms,
        selector="selector",
    )
    diagnostic = diagnostic_gate(
        diagnostic="diagnostic", fields=fields,
        comparators=(candidate, *controls), reference=reference, rows=rows,
        comparisons=comparisons, mechanisms=mechanisms,
        selector="diagnostic_selector",
    )
    decoder = decoder_only_gate(
        fields=fields, masked_static="masked_static", inherited_static="raw_static",
        rows=rows, comparisons=comparisons,
    )
    assert admitted["pass"]
    assert diagnostic["pass"] and diagnostic["admission_eligible"] is False
    assert decoder["pass"]


@pytest.mark.parametrize("kind", ["ap", "ci", "budget", "mechanism", "coverage"])
def test_candidate_gate_fails_each_required_component(kind: str) -> None:
    fields, candidate, controls, reference, rows, comparisons, mechanisms = _gate_fixture()
    if kind == "ap":
        rows[("f", 0, candidate)]["onset"]["average_precision"] = 0.4
    elif kind == "ci":
        comparisons[("f", 0, candidate, "control")][
            "paired_month_mean_ap_difference_bootstrap_95"
        ] = [-0.1, 0.2]
    elif kind == "budget":
        rows[("f", 0, candidate)]["work"]["attempted_senses"] = 1
    elif kind == "mechanism":
        mechanisms[("f", 0, "selector")]["pass"] = False
    else:
        rows[("f", 0, "control")]["episodes"]["coverage_at_hours"]["3"] = 3
    result = candidate_gate(
        candidate=candidate, fields=fields, controls=controls, reference=reference,
        rows=rows, comparisons=comparisons, mechanisms=mechanisms,
        selector="selector",
    )
    assert not result["pass"]


def test_selection_uses_worst_case_then_mean_then_stable_id() -> None:
    rows = {}
    for phase in (0, 1):
        for policy, ap in (("a", 0.7), ("b", 0.8), ("control", 0.4)):
            rows[("f", phase, policy)] = {"onset": {"average_precision": ap}}
    selected, rankings = select_candidate(
        candidates=("a", "b"), controls_by_candidate={"a": ("control",),
        "b": ("control",)}, fields=("f",), rows=rows,
    )
    assert selected == "b"
    assert rankings["b"]["minimum_full_onset_ap_gain"] > rankings["a"]["minimum_full_onset_ap_gain"]


def test_decoder_gate_rejects_two_missing_action_fingerprints():
    fields, _, _, _, rows, comparisons, _ = _gate_fixture()
    for phase in (0, 1):
        for name in ("masked_static", "raw_static"):
            rows[("f", phase, name)].pop("action_sha256")
    assert not decoder_only_gate(fields=fields, masked_static="masked_static",
        inherited_static="raw_static", rows=rows, comparisons=comparisons)["pass"]


@pytest.mark.parametrize("metric,key", (("onset", "average_precision"), ("event_state", "false_alarm_rate")))
def test_nonfinite_candidate_metrics_fail_closed(metric, key):
    fields, candidate, controls, reference, rows, comparisons, mechanisms = _gate_fixture()
    rows[("f", 0, candidate)][metric][key] = float("nan")
    with pytest.raises(ValueError, match="invalid gate"):
        candidate_gate(candidate=candidate, fields=fields, controls=controls,
            reference=reference, rows=rows, comparisons=comparisons,
            mechanisms=mechanisms, selector="selector")
