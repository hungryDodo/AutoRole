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
from autorole.data.p1r_flocklab_online_feedback import (
    kl_ucb_index,
    kl_ucb_plus_index,
    load_online_feedback_config,
    roll_reset_kl_ucb,
    run_consumed_month_pilot,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_reset_kl_ucb_consumed_pilot.yaml"
PLUS_CONFIG = ROOT / "configs/tasks/flocklab_kl_ucb_plus_consumed_pilot.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_online_feedback.py"


def _trace(steps: int, month: str, *, phase: float = 0.0) -> FlockLabSkyTrace:
    nodes = tuple(range(1, 7))
    prr = np.full((steps, 6, 6), 0.2, dtype=np.float64)
    for time in range(steps):
        for source in range(6):
            prr[time, source, source] = 1.0
            for relay in range(6):
                if relay != source:
                    prr[time, source, relay] = 0.70 + 0.18 * (
                        0.5 + 0.5 * np.sin(phase + 0.19 * time + source + relay)
                    )
        for source in range(1, 6):
            prr[time, source, 0] = 0.2
        prr[time, 1, 0] = 0.9
        for source in range(2, 6):
            prr[time, source, 1] = 0.9
    timestamps = tuple(
        datetime(2019, int(month[-2:]), 1, tzinfo=timezone.utc)
        + timedelta(hours=2 * step)
        for step in range(steps)
    )
    return FlockLabSkyTrace(
        timestamps=timestamps,
        test_ids=tuple(range(steps)),
        node_ids=nodes,
        prr=prr,
        audit={"synthetic_fixture": True, "month": month},
    )


def test_config_freezes_consumed_months_and_published_kl_ucb_formula() -> None:
    config = load_online_feedback_config(CONFIG)
    assert config.evaluation_months == (("2019-10", 130), ("2019-11", 108))
    assert config.min_static_improvement == 0.15
    assert config.min_existing_feedback_improvement == 0.03
    assert config.min_positive_cases == 4
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert document["policy"]["exploration_c"] == 0.0
    assert document["information_boundary"]["forbidden"][3] == "december_or_later"
    plus = load_online_feedback_config(PLUS_CONFIG)
    assert plus.policy_name == "reset_kl_ucb_plus"
    assert plus.index_variant == "log_t_over_n"


def test_config_rejects_policy_or_month_mutation(tmp_path: Path) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    for field, value in (("exploration_c", 3.0), ("name", "custom")):
        mutated = deepcopy(document)
        mutated["policy"][field] = value
        path = tmp_path / f"{field}.yaml"
        path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match="policy contract"):
            load_online_feedback_config(path)
    mutated = deepcopy(document)
    mutated["source"]["consumed_evaluation_months"]["2019-12"] = 1
    path = tmp_path / "fresh.yaml"
    path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="consumed October/November"):
        load_online_feedback_config(path)
    plus = yaml.safe_load(PLUS_CONFIG.read_text(encoding="utf-8"))
    plus["policy"]["index"] = "max_q_where_n_kl_le_log_t"
    path = tmp_path / "plus-index.yaml"
    path.write_text(yaml.safe_dump(plus, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="policy contract"):
        load_online_feedback_config(path)


def test_kl_ucb_index_is_bounded_monotone_and_matches_c0_equation() -> None:
    low = kl_ucb_index(0.4, 8, 12)
    high_count = kl_ucb_index(0.4, 32, 40)
    assert 0.4 < high_count < low < 1.0
    divergence = 0.4 * np.log(0.4 / low) + 0.6 * np.log(0.6 / (1.0 - low))
    assert 8 * divergence == pytest.approx(np.log(12), abs=1e-12)


def test_kl_ucb_plus_uses_only_count_normalized_exploration_budget() -> None:
    standard = kl_ucb_index(0.4, 8, 12)
    plus = kl_ucb_plus_index(0.4, 8, 12)
    divergence = 0.4 * np.log(0.4 / plus) + 0.6 * np.log(0.6 / (1.0 - plus))
    assert 0.4 < plus < standard
    assert 8 * divergence == pytest.approx(np.log(12 / 8), abs=1e-12)


def test_current_outcome_cannot_change_same_cut_action_but_changes_future() -> None:
    pools = {0: (1, 2, 3)}
    left = np.full((5, 5, 5), 0.2)
    right = left.copy()
    for matrix in (left, right):
        matrix[:, np.arange(5), np.arange(5)] = 1.0
        matrix[:, 1:4, 4] = 0.9
    left[0, 0, 1], right[0, 0, 1] = 0.0, 1.0
    got_left = roll_reset_kl_ucb(left, (0,), 4, pools)
    got_right = roll_reset_kl_ucb(right, (0,), 4, pools)
    assert got_left.relays[0] == got_right.relays[0] == (1,)
    assert got_left.success[0] != got_right.success[0]
    assert got_left.relays[3:] != got_right.relays[3:]


def test_reward_identity_is_necessary_and_work_neutral() -> None:
    trace = _trace(18, "2019-10", phase=0.7)
    pools = {1: (2, 3, 4)}
    correct = roll_reset_kl_ucb(trace.prr, (1,), 0, pools)
    shuffled = roll_reset_kl_ucb(
        trace.prr, (1,), 0, pools, shuffle_update_identity=True
    )
    assert len(correct.losses) == len(shuffled.losses) == 18
    assert correct.relays[:3] == shuffled.relays[:3]
    assert correct.relays != shuffled.relays


def test_kl_ucb_plus_changes_only_post_initialization_actions() -> None:
    prr = np.full((18, 5, 5), 0.2)
    prr[:, np.arange(5), np.arange(5)] = 1.0
    prr[:, 1:4, 4] = 1.0
    prr[:, 0, 1:4] = np.random.default_rng(0).uniform(0.05, 0.95, (18, 3))
    pools = {0: (1, 2, 3)}
    standard = roll_reset_kl_ucb(prr, (0,), 4, pools)
    plus = roll_reset_kl_ucb(
        prr, (0,), 4, pools, index_variant="log_t_over_n"
    )
    assert standard.relays[:3] == plus.relays[:3] == ((1,), (2,), (3,))
    assert standard.relays != plus.relays


def test_consumed_pilot_has_full_denominators_and_whole_arm_work() -> None:
    for config_path in (CONFIG, PLUS_CONFIG):
        result = run_consumed_month_pilot(
            _trace(223, "2019-07"),
            {
                "2019-10": _trace(130, "2019-10", phase=0.5),
                "2019-11": _trace(108, "2019-11", phase=1.1),
            },
            load_online_feedback_config(config_path),
        )
        assert result["confirmation_evidence"] is False
        assert result["information_boundary"]["december_or_later_opened"] is False
        for month, expected in (("2019-10", 130), ("2019-11", 108)):
            row = result["months"][month]
            assert len(row["candidate_losses_by_test"]) == expected
            assert len(row["case_rows"]) == 6
            assert sum(case["tests"] for case in row["case_rows"]) == expected
            work = list(row["modeled_work_by_arm"].values())
            assert all(item == work[0] for item in work)
            assert row["privileged"]["month_hindsight_static_admission_eligible"] is False


def test_dry_run_does_not_open_data_or_write(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--output-json", str(output)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and payload["confirmation_evidence"] is False
    assert payload["december_or_later_opened"] is False
    assert payload["writes_output"] is False and not output.exists()

    plus = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--config", str(PLUS_CONFIG)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(plus.stdout)["policy"] == "reset_kl_ucb_plus"
