from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.flocklab_sky_trace import FlockLabSkyTrace
from autorole.data.p1r_flocklab_factorized_teacher import (
    load_factorized_teacher_config,
    roll_factorized_kl_ucb_plus,
    run_factorized_teacher_pilot,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_factorized_selected_hop_teacher_consumed.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_factorized_teacher.py"
NODE_IDS = (1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 32, 33)


def _trace(steps: int, month: str, phase: int) -> FlockLabSkyTrace:
    count = len(NODE_IDS)
    prr = np.full((steps, count, count), 0.15, dtype=np.float64)
    prr[:, np.arange(count), np.arange(count)] = 1.0
    prr[:, 1:, 0] = 0.2
    prr[:, 1, 0] = 0.9
    prr[:, 2:, 1] = 0.9
    for time in range(steps):
        if (time // 20 + phase) % 2:
            prr[time, 1, 0] = 0.35
            prr[time, 2, 0] = 0.9
            prr[time, 3:, 2] = 0.9
    timestamps = tuple(
        datetime(2019, int(month[-2:]), 1, tzinfo=timezone.utc)
        + timedelta(hours=2 * index)
        for index in range(steps)
    )
    return FlockLabSkyTrace(
        timestamps=timestamps,
        test_ids=tuple(range(steps)),
        node_ids=NODE_IDS,
        prr=prr,
        audit={"synthetic_fixture": True, "month": month},
    )


def test_config_freezes_factorized_feedback_and_consumed_roster() -> None:
    config = load_factorized_teacher_config(CONFIG)
    assert config.evaluation_months == (
        ("2019-10", 130), ("2019-11", 108), ("2019-12", 100)
    )
    assert config.min_existing_improvement == 0.05
    assert config.min_positive_months == 2
    assert config.min_worst_month_improvement == -0.01


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("teacher", "route_score", "sum", "recipe changed"),
        ("evaluation", "min_positive_months", 1, "gate changed"),
        ("evaluation", "promotion_only", "fresh", "promotion boundary"),
        ("controls", "identity_control", "none", "controls changed"),
        ("information_boundary", "admission_eligible", True, "information boundary"),
    ],
)
def test_config_rejects_mechanism_or_gate_mutation(
    tmp_path: Path, section: str, field: str, value, match: str
) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutated = deepcopy(document)
    mutated[section][field] = value
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_factorized_teacher_config(path)


def test_current_selected_hop_cannot_change_same_cut_action() -> None:
    pools = {0: (1, 2, 3)}
    left = np.full((8, 5, 5), 0.3)
    right = left.copy()
    for matrix in (left, right):
        matrix[:, np.arange(5), np.arange(5)] = 1.0
        matrix[:, 1:4, 4] = 0.8
    left[0, 0, 1], right[0, 0, 1] = 0.0, 1.0
    got_left = roll_factorized_kl_ucb_plus(left, (0,), 4, pools).arm
    got_right = roll_factorized_kl_ucb_plus(right, (0,), 4, pools).arm
    assert got_left.relays[0] == got_right.relays[0] == (1,)
    assert got_left.success[0] != got_right.success[0]
    assert got_left.relays[3:] != got_right.relays[3:]


def test_selected_second_hop_state_is_shared_only_after_action() -> None:
    pools = {0: (2, 3, 4), 1: (3, 2, 4)}
    left = np.full((9, 6, 6), 0.4)
    right = left.copy()
    for matrix in (left, right):
        matrix[:, np.arange(6), np.arange(6)] = 1.0
        matrix[:, 0:2, 2:5] = 0.8
        matrix[:, 2:5, 5] = 0.7
    left[0, 2, 5], right[0, 2, 5] = 0.0, 1.0
    got_left = roll_factorized_kl_ucb_plus(left, (0, 1), 5, pools).arm
    got_right = roll_factorized_kl_ucb_plus(right, (0, 1), 5, pools).arm
    assert got_left.relays[0] == got_right.relays[0] == (2, 3)
    assert got_left.relays[3:] != got_right.relays[3:]


def test_identity_control_preserves_observation_and_action_denominators() -> None:
    pools = {0: (1, 2, 3)}
    prr = np.random.default_rng(7).uniform(0.1, 0.9, (12, 5, 5))
    prr[:, np.arange(5), np.arange(5)] = 1.0
    correct = roll_factorized_kl_ucb_plus(prr, (0,), 4, pools)
    shifted = roll_factorized_kl_ucb_plus(
        prr, (0,), 4, pools, shuffle_update_identity=True
    )
    assert len(correct.arm.losses) == len(shifted.arm.losses) == 12
    assert correct.first_hop_observations == shifted.first_hop_observations == 12
    assert correct.second_hop_observations == shifted.second_hop_observations == 12
    assert correct.arm.relays[:3] == shifted.arm.relays[:3]
    assert correct.arm.relays != shifted.arm.relays


def test_pilot_keeps_full_months_and_marks_global_pooling_ineligible() -> None:
    result = run_factorized_teacher_pilot(
        _trace(223, "2019-07", 0),
        {
            "2019-10": _trace(130, "2019-10", 0),
            "2019-11": _trace(108, "2019-11", 1),
            "2019-12": _trace(100, "2019-12", 0),
        },
        load_factorized_teacher_config(CONFIG),
    )
    assert tuple(result["months"]) == ("2019-10", "2019-11", "2019-12")
    for month, expected in (("2019-10", 130), ("2019-11", 108), ("2019-12", 100)):
        row = result["months"][month]
        assert len(row["candidate_losses_by_test"]) == expected
        assert sum(case["tests"] for case in row["case_rows"]) == expected
        work = list(row["modeled_work_by_arm"].values())
        assert all(item == work[0] for item in work)
    boundary = result["information_boundary"]
    assert boundary["global_pooling_admission_eligible"] is False
    assert boundary["global_telemetry_accounted"] is False
    assert boundary["january_or_later_opened"] is False


def test_dry_run_does_not_open_data_or_write(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run",
            "--data-root",
            str(tmp_path / "absent"),
            "--output-json",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["causal_global_headroom_only"] is True
    assert payload["admission_eligible"] is False
    assert payload["writes_output"] is False and not output.exists()
