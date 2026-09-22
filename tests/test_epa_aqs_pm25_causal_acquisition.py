from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import queue
from types import SimpleNamespace
import subprocess
import sys

import numpy as np
import pytest

import autorole.data.epa_aqs_pm25_causal_acquisition as acquisition
from autorole.data.epa_aqs_pm25_causal_acquisition import (
    BUDGETED,
    CANDIDATES,
    CONTROLS,
    POLICIES,
    _acquired_score,
    evaluate_causal_acquisition,
    fit_mapping,
    fixed_masks,
    load_causal_acquisition_config,
    local_clock,
    mechanism_check,
    replay_policy,
    validate_parent_results,
)
from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import (
    comparison_seed,
    metric_row,
    paired_month_comparison,
)
from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData


OFFSETS = {"chicago": -6, "philadelphia": -5, "minneapolis": -6}
ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/data/run_epa_aqs_pm25_causal_acquisition.py"


def _runner_module():
    spec = importlib.util.spec_from_file_location("epa_causal_acquisition_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _RunnerQueue:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.closed = False
        self.joined = False

    def get(self, *, timeout):
        value = next(self.messages)
        if isinstance(value, BaseException):
            raise value
        return value

    def close(self):
        self.closed = True

    def join_thread(self):
        self.joined = True


class _RunnerProcess:
    def __init__(self, *, target, args, alive):
        self.target = target
        self.args = args
        self.alive = alive
        self.pid = 1234
        self.terminated = False
        self.joins = []

    def start(self):
        pass

    def join(self, timeout=None):
        self.joins.append(timeout)

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True
        self.alive = False


class _RunnerContext:
    def __init__(self, messages, *, alive=False):
        self.queue = _RunnerQueue(messages)
        self.alive = alive
        self.process = None

    def Queue(self):
        return self.queue

    def Process(self, *, target, args):
        self.process = _RunnerProcess(target=target, args=args, alive=self.alive)
        return self.process


def _clock(values):
    iterator = iter(values)
    return lambda: next(iterator)


def _trace(deployment: str = "chicago", year: int = 2023, nodes: int = 6) -> EPAAQSFieldTrace:
    offset = OFFSETS[deployment]
    local_start = datetime(year, 1, 1, tzinfo=timezone(timedelta(hours=offset)))
    timestamps = tuple(
        (local_start + timedelta(hours=hour)).astimezone(timezone.utc)
        for hour in range(8760)
    )
    values = np.zeros((8760, nodes), dtype=np.float64)
    observed = np.ones((8760, nodes), dtype=np.bool_)
    qualifiers = np.full((8760, nodes), "", dtype="<U1")
    coordinates = np.asarray([
        (0.0, 0.0), (1.0, 1.0), (0.0, 0.01),
        (0.0, 0.02), (1.0, 1.01), (1.0, 1.02),
    ], dtype=np.float64)[:nodes]
    for value in (values, observed, qualifiers, coordinates):
        value.setflags(write=False)
    return EPAAQSFieldTrace(
        deployment, year, timestamps,
        tuple(f"{deployment}-{node}" for node in range(nodes)),
        coordinates, values, observed, qualifiers,
        {"held_values_opened": False},
    )


def _label(nodes: int = 6) -> LabelData:
    severity = np.full((8760, nodes), 0.2, dtype=np.float64)
    valid = np.ones((8760, nodes), dtype=np.bool_)
    field_valid = np.ones(8760, dtype=np.bool_)
    field_event = np.zeros(8760, dtype=np.bool_)
    for ordinal, onset in enumerate(range(48, 8758, 48)):
        state = ordinal % 2
        severity[onset - 2, state] = 1.5
        severity[onset, state] = 2.0
        responders = (2, 3) if state == 0 or nodes < 6 else (4, 5)
        severity[onset, responders] = 2.0
        field_event[onset] = True
    extent = np.sum(severity >= 1.0, axis=1).astype(np.int64)
    for value in (severity, valid, field_valid, field_event, extent):
        value.setflags(write=False)
    return LabelData(severity, valid, field_valid, field_event, extent)


@pytest.fixture(scope="module")
def fitted() -> tuple[EPAAQSFieldTrace, LabelData, dict[str, object]]:
    trace, label = _trace(), _label()
    return trace, label, fit_mapping(trace, label, -6)


def _parents(calibration_hash: str = "a" * 64) -> tuple[dict[str, object], dict[str, object]]:
    profile = {
        "schema": "autorole.epa_aqs_pm25_pollution_event_profile_result",
        "selected_task_label": "fit_ar95_spatial_change",
        "decision": "EPA_AQS_EVENT_TASK_PROFILE_READY__BUILD_PARALLEL_SENTINEL_MATRIX",
        "checks": {"held_2024_values_opened": False},
        "calibrations": {
            field: {"change_calibration_sha256": calibration_hash}
            for field in (
                "philadelphia_selection_2022",
                "philadelphia_temporal_replication_2023",
                "chicago_cross_geometry_replication_2023",
                "minneapolis_cross_geometry_replication_2023",
            )
        },
    }
    sentinel = {
        "schema": "autorole.epa_aqs_pm25_sentinel_role_factorial_result",
        "decision": "EPA_AQS_FAST_LOCAL_CONTENTION_CEILING_ONLY__REJECT_SLOW_ROLE_AND_TEST_PAID_ACCESS",
        "checks": {"held_2024_values_opened": False},
    }
    return profile, sentinel


def test_config_is_canonical_and_poison_is_rejected(tmp_path: Path) -> None:
    config = load_causal_acquisition_config()
    assert config["task"]["attempted_senses_per_budgeted_arm"] == 35_040
    assert config["source"]["held_values_opened"] is False
    text = Path(acquisition.DEFAULT_CONFIG).read_text(encoding="utf-8")
    poison = tmp_path / "poison.yaml"
    poison.write_text(text.replace("minimum_comparable_months: 3", "minimum_comparable_months: 2"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_causal_acquisition_config(poison)


def test_parent_decision_and_held_guard_are_fail_closed() -> None:
    profile, sentinel = _parents()
    validate_parent_results(profile, sentinel)
    poisoned = deepcopy(profile)
    poisoned["checks"]["held_2024_values_opened"] = True
    with pytest.raises(ValueError, match="parent decision"):
        validate_parent_results(poisoned, sentinel)


def test_fixed_masks_do_not_require_all_nodes_and_clock_has_12_local_months() -> None:
    trace, label = _trace(), _label()
    node_valid = label.node_valid.copy()
    node_valid[100, 5] = False
    node_valid.setflags(write=False)
    changed = LabelData(label.severity, node_valid, label.field_valid, label.field_event, label.extent)
    event_valid, onset_risk, onset_truth = fixed_masks(changed)
    assert event_valid[100] and onset_risk[100]
    assert int(onset_truth.sum()) == int(label.field_event.sum())
    months, weekdays, hours = local_clock(trace, -6)
    assert months[0] == "2023-01" and months[-1] == "2023-12"
    assert len(set(months)) == 12 and int(weekdays[0]) == 6 and int(hours[0]) == 0


def test_acquired_score_needs_tminus1_and_t_but_not_tminus2() -> None:
    label = _label()
    valid = label.node_valid.copy()
    valid[9, :2] = False
    valid.setflags(write=False)
    severity = label.severity.copy()
    severity[10, :2] = 3.0
    severity.setflags(write=False)
    changed = LabelData(severity, valid, label.field_valid, label.field_event, label.extent)
    attempted = np.zeros_like(valid)
    attempted[9:11, :2] = True
    score = _acquired_score(changed, attempted)
    assert score[10] == 3.0


def test_fit_mapping_learns_two_states_and_fit_frozen_schedules(fitted) -> None:
    _, _, plan = fitted
    assert plan["sentinels"] == (0, 1)
    assert plan["threshold"] == pytest.approx(0.2)
    assert plan["state_allocation_distinct"] is True
    assert all(not row["fallback"] for row in plan["state_support"].values())
    assert plan["state_pairs"][0] != plan["state_pairs"][1]
    assert plan["periodic_period"] >= 2
    assert 1 <= len(plan["compiled_cells"]) <= 168
    assert len(plan["sha256"]) == 64


def test_all_nine_policies_have_declared_budget_and_ceiling_semantics(fitted) -> None:
    trace, label, plan = fitted
    replays = {policy: replay_policy(trace, label, plan, policy, -6) for policy in POLICIES}
    assert all(replays[policy]["work"]["attempted_senses"] == 35_040 for policy in BUDGETED)
    assert replays["all_node_sensing_ceiling"]["work"]["attempted_senses"] == 6 * 8760
    assert replays["same_cut_privileged_responder_top2_ceiling"]["work"]["attempted_senses"] == 35_040
    assert replays["same_cut_privileged_responder_top2_ceiling"]["uses_same_cut_privileged_values"]
    assert all(not replays[policy]["uses_same_cut_privileged_values"] for policy in BUDGETED)


def test_tail_and_overlap_requests_are_denied_without_out_of_range_lease(fitted) -> None:
    trace, label, plan = fitted
    requests = np.zeros(8760, dtype=np.bool_)
    requests[[10, 11, 8758, 8759]] = True
    states = np.full(8760, plan["sentinels"][0], dtype=np.int64)
    replay = replay_policy(
        trace, label, plan, CANDIDATES[0], -6,
        requests_override=requests, states_override=states,
    )
    assert replay["accepted_request_hours"] == (10,)
    assert replay["denied_request_hours"] == (11, 8758, 8759)
    assert max(replay["accepted_request_hours"]) + 2 < 8760
    assert replay["flex_pairs"][11] == replay["flex_pairs"][12] == plan["state_pairs"][plan["sentinels"][0]]


def test_periodic_and_compiled_controls_use_future_two_hour_leases(fitted) -> None:
    trace, label, plan = fitted
    periodic = replay_policy(trace, label, plan, "public_periodic_static_responder_pair", -6)
    assert periodic["accepted_request_hours"][0] == 0
    assert periodic["flex_pairs"][1] == periodic["flex_pairs"][2] == plan["static_pair"]
    compiled = replay_policy(trace, label, plan, "fit_weekhour_compiled_static_responder_pair", -6)
    first = compiled["accepted_request_hours"][0]
    assert compiled["flex_pairs"][first + 1] == compiled["flex_pairs"][first + 2] == plan["static_pair"]


def test_missing_current_sample_is_charged_but_not_successful(fitted) -> None:
    trace, label, plan = fitted
    baseline = replay_policy(trace, label, plan, "fit_static_responder_pair", -6)
    node = plan["sentinels"][0]
    observed = trace.observed.copy()
    values = trace.values.copy()
    observed[100, node] = False
    values[100, node] = np.nan
    observed.setflags(write=False)
    values.setflags(write=False)
    changed = EPAAQSFieldTrace(
        trace.deployment, trace.year, trace.timestamps_gmt, trace.node_ids,
        trace.coordinates_lat_lon, values, observed, trace.qualifiers, trace.audit,
    )
    replay = replay_policy(changed, label, plan, "fit_static_responder_pair", -6)
    assert replay["work"]["attempted_senses"] == baseline["work"]["attempted_senses"]
    assert replay["work"]["successful_current_samples"] == baseline["work"]["successful_current_samples"] - 1


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_mechanism_interventions_enforce_prefix_and_non_sentinel_independence(fitted, candidate) -> None:
    trace, label, plan = fitted
    check = mechanism_check(trace, label, plan, candidate, -6)
    assert check["pass"] is True
    assert check["isolated_single_request"]["only_tplus1_tplus2_changed"] is True
    assert check["future_score_prefix_invariant"] is True
    assert check["sentinel_score_intervention"]["action_changed"] is True
    assert check["downstream_propagation_is_resolver_mediated"] is True
    assert check["unsensed_non_sentinel_values_do_not_change_actions"] is True


def test_mechanism_gate_fails_when_score_cannot_change_candidate_actions() -> None:
    trace, label = _trace(nodes=4), _label(nodes=4)
    changed = fit_mapping(trace, label, -6)
    for candidate in CANDIDATES:
        check = mechanism_check(trace, label, changed, candidate, -6)
        assert check["observation_conditioned_action_difference"] is False
        assert check["pass"] is False


def test_metrics_keep_false_alarm_denominators_and_never_detected_episodes(fitted) -> None:
    trace, label, plan = fitted
    replay = replay_policy(trace, label, plan, "public_staggered_responder_pairs", -6)
    row = metric_row(label, replay["score"], replay["work"], (0, 2, 3, 6))
    assert row["event_state"]["false_alarm_denominator"] > 0
    assert row["onset"]["false_alarm_denominator"] > 0
    assert row["episodes"]["episodes"] == int(label.field_event.sum())
    assert row["episodes"]["detected_ever"] + row["episodes"]["never_detected"] == row["episodes"]["episodes"]


def test_paired_local_month_bootstrap_is_deterministic_and_field_scoped(fitted) -> None:
    trace, label, plan = fitted
    left = replay_policy(trace, label, plan, CANDIDATES[0], -6)
    right = replay_policy(trace, label, plan, CONTROLS[1], -6)
    kwargs = dict(
        field="field-a", label=label, candidate=left, control=right,
        samples=100, base_seed=7, minimum_onsets=2, minimum_months=3,
    )
    first = paired_month_comparison(**kwargs)
    second = paired_month_comparison(**kwargs)
    assert first == second and first["months"] == 12
    assert comparison_seed(7, "field-a", left["policy"], right["policy"]) != comparison_seed(
        7, "field-b", left["policy"], right["policy"]
    )


def test_full_synthetic_evaluator_emits_36_rows_40_comparisons_and_fail_closed_gate(monkeypatch) -> None:
    config = load_causal_acquisition_config()
    label = _label()
    traces = {
        ("philadelphia", 2021): _trace("philadelphia", 2021),
        ("philadelphia", 2022): _trace("philadelphia", 2022),
        ("philadelphia", 2023): _trace("philadelphia", 2023),
        ("chicago", 2022): _trace("chicago", 2022),
        ("chicago", 2023): _trace("chicago", 2023),
        ("minneapolis", 2022): _trace("minneapolis", 2022),
        ("minneapolis", 2023): _trace("minneapolis", 2023),
    }
    calibration = SimpleNamespace(sha256="a" * 64)
    monkeypatch.setattr(acquisition, "fit_change_calibration", lambda *args, **kwargs: calibration)
    monkeypatch.setattr(acquisition, "change_label", lambda *args, **kwargs: label)
    profile, sentinel = _parents()
    result = evaluate_causal_acquisition(traces, config, profile, sentinel)
    json.dumps(result, allow_nan=False)
    assert result["checks"]["rows"] == result["checks"]["expected_rows"] == 36
    assert result["checks"]["comparisons"] == result["checks"]["expected_comparisons"] == 40
    assert len(result["mechanism_checks"]) == 8
    assert result["selected_candidate"] in CANDIDATES
    assert result["decision"].endswith("REJECT_WITHOUT_OPENING_HELD_BOUNDARY")
    assert result["checks"]["held_2024_values_opened"] is False


def test_parent_calibration_mismatch_rejects_before_result(monkeypatch) -> None:
    config = load_causal_acquisition_config()
    traces = {
        ("philadelphia", 2021): _trace("philadelphia", 2021),
        ("philadelphia", 2022): _trace("philadelphia", 2022),
        ("philadelphia", 2023): _trace("philadelphia", 2023),
        ("chicago", 2022): _trace("chicago", 2022),
        ("chicago", 2023): _trace("chicago", 2023),
        ("minneapolis", 2022): _trace("minneapolis", 2022),
        ("minneapolis", 2023): _trace("minneapolis", 2023),
    }
    monkeypatch.setattr(
        acquisition, "fit_change_calibration",
        lambda *args, **kwargs: SimpleNamespace(sha256="b" * 64),
    )
    profile, sentinel = _parents("a" * 64)
    with pytest.raises(ValueError, match="no longer reproduces"):
        evaluate_causal_acquisition(traces, config, profile, sentinel)


def test_experiment_wrapper_passes_data_root_as_keyword(monkeypatch, tmp_path: Path) -> None:
    config = {"source": {}}
    parents = ({"profile": True}, {"sentinel": True})
    boundary = {"boundary": True}
    traces = {("trace", 1): object()}
    monkeypatch.setattr(acquisition, "load_causal_acquisition_config", lambda path: config)
    monkeypatch.setattr(acquisition, "load_parent_results", lambda value: parents)
    monkeypatch.setattr(acquisition, "load_boundary", lambda: boundary)

    def load_fields(value, *, root):
        assert value is boundary
        assert root == tmp_path
        return traces

    monkeypatch.setattr(acquisition, "load_development_fields", load_fields)
    monkeypatch.setattr(
        acquisition,
        "evaluate_causal_acquisition",
        lambda loaded, cfg, profile, sentinel: {
            "traces": loaded is traces,
            "config": cfg is config,
            "parents": (profile, sentinel) == parents,
        },
    )
    assert acquisition.run_causal_acquisition_experiment("config.yaml", tmp_path) == {
        "traces": True,
        "config": True,
        "parents": True,
    }


def test_runner_dry_run_is_source_parent_held_and_write_free(tmp_path: Path) -> None:
    absent = tmp_path / "absent"
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_causal_acquisition.py",
         "--data-root", str(absent)],
        check=True, capture_output=True, text=True,
    )
    result = json.loads(completed.stdout)
    assert result["ready"] is True and result["actual"] is False
    assert result["opens_source"] is False
    assert result["opens_parent_results"] is False
    assert result["opens_held_2024_or_Detroit"] is False
    assert result["writes_output"] is False
    assert result["expected_rows"] == 36 and result["expected_comparisons"] == 40
    assert not absent.exists()


def test_runner_enforces_live_memory_and_wall_bounds() -> None:
    runner = _runner_module()
    memory_context = _RunnerContext([("success", {}, 1)], alive=True)
    with pytest.raises(MemoryError, match="live peak-RSS"):
        runner._run_child(
            config_path=ROOT / "config.yaml",
            data_root=ROOT / "data",
            maximum_seconds=1.0,
            maximum_peak_rss_bytes=99,
            context=memory_context,
            clock=_clock([0.0]),
            rss_reader=lambda pid: 100,
        )
    assert memory_context.process.terminated
    assert memory_context.queue.closed and memory_context.queue.joined

    timeout_context = _RunnerContext(
        [queue.Empty(), queue.Empty()], alive=True
    )
    with pytest.raises(TimeoutError, match="wall-time"):
        runner._run_child(
            config_path=ROOT / "config.yaml",
            data_root=ROOT / "data",
            maximum_seconds=1.0,
            maximum_peak_rss_bytes=100,
            context=timeout_context,
            clock=_clock([0.0, 0.2, 1.1]),
            rss_reader=lambda pid: 1,
        )
    assert timeout_context.process.terminated
    assert timeout_context.queue.closed and timeout_context.queue.joined


def test_runner_returns_child_failure_without_publication() -> None:
    runner = _runner_module()
    context = _RunnerContext([
        ("error", "ValueError", "bad replay", "child traceback", 50)
    ])
    with pytest.raises(RuntimeError, match="ValueError: bad replay"):
        runner._run_child(
            config_path=ROOT / "config.yaml",
            data_root=ROOT / "data",
            maximum_seconds=1.0,
            maximum_peak_rss_bytes=100,
            context=context,
            clock=_clock([0.0, 0.1, 0.2, 0.3]),
            rss_reader=lambda pid: 40,
        )
    assert context.queue.closed and context.queue.joined


def _install_actual_runner(monkeypatch, tmp_path: Path, *, existing_output: bool):
    runner = _runner_module()
    config_path = tmp_path / "configs/tasks/epa_aqs_pm25_causal_acquisition_feasibility.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("canonical\n", encoding="utf-8")
    profile = tmp_path / "outputs/profile.json"
    sentinel = tmp_path / "outputs/sentinel.json"
    profile.parent.mkdir(parents=True)
    profile.write_text("profile\n", encoding="utf-8")
    sentinel.write_text("sentinel\n", encoding="utf-8")
    output = tmp_path / "outputs/result.json"
    if existing_output:
        output.write_text("retained\n", encoding="utf-8")
    config = {
        "output_json": "outputs/result.json",
        "boundaries": {
            "maximum_single_thread_wall_seconds": 10,
            "maximum_peak_rss_bytes": 1000,
        },
    }
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(acquisition, "DEFAULT_CONFIG", config_path)
    monkeypatch.setattr(acquisition, "PROFILE", profile)
    monkeypatch.setattr(acquisition, "SENTINEL_PARENT", sentinel)
    monkeypatch.setattr(acquisition, "load_causal_acquisition_config", lambda path: config)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    return runner, output


def test_actual_runner_rejects_existing_output(monkeypatch, tmp_path: Path) -> None:
    runner, output = _install_actual_runner(
        monkeypatch, tmp_path, existing_output=True
    )
    monkeypatch.setattr(runner, "_repository_state", lambda: ("head", ""))
    with pytest.raises(FileExistsError, match="absent, ignored and non-symlink"):
        runner.main(["--actual"])
    assert output.read_text(encoding="utf-8") == "retained\n"


def test_actual_runner_rejects_repository_mutation(monkeypatch, tmp_path: Path) -> None:
    runner, output = _install_actual_runner(
        monkeypatch, tmp_path, existing_output=False
    )
    states = iter((("head", ""), ("head", " M mutated")))
    monkeypatch.setattr(runner, "_repository_state", lambda: next(states))
    monkeypatch.setattr(
        runner,
        "_run_child",
        lambda **kwargs: (
            {"decision": "unused", "selected_candidate": "unused"}, 1.0, 50
        ),
    )
    with pytest.raises(RuntimeError, match="changed during"):
        runner.main(["--actual"])
    assert not output.exists()
