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
from autorole.data.p1r_flocklab_cross_month import CrossMonthConfig, fit_frozen_recipe
from autorole.data.p1r_flocklab_exp3s_mode import (
    MODE_PASSIVE,
    MODE_PROBE,
    _exp3s_update,
    load_configs,
    roll_exp3s_modes,
    run_exp3s_mode_pilot,
)
from autorole.data.p1r_flocklab_persistent_probe import _recipe_inputs


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_exp3s_probe_passive_mode_consumed.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_exp3s_mode.py"
NODE_IDS = (1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 32, 33)
POOLS = {
    1: (3, 15, 2), 2: (3, 15, 32), 4: (3, 15, 32),
    6: (3, 23, 15), 8: (3, 15, 32), 13: (25, 11, 26),
    15: (32, 3, 1), 16: (3, 23, 20), 17: (25, 23, 11),
    19: (26, 25, 23), 20: (26, 25, 23), 22: (3, 23, 20),
    24: (23, 26, 20), 27: (23, 3, 20), 28: (3, 23, 25),
    33: (3, 32, 15),
}


def _trace(steps: int, month: str, phase: int = 0) -> FlockLabSkyTrace:
    count = len(NODE_IDS)
    prr = np.full((steps, count, count), 0.15, dtype=np.float64)
    prr[:, np.arange(count), np.arange(count)] = 1.0
    index = {node_id: offset for offset, node_id in enumerate(NODE_IDS)}
    sink = index[10]
    relays = sorted({relay for pool in POOLS.values() for relay in pool})
    for relay in relays:
        prr[:, index[relay], sink] = 0.5
    for source, pool in POOLS.items():
        for relay in pool:
            prr[:, index[source], index[relay]] = 1.0
    if month != "2019-07":
        for relay in relays:
            prr[:, index[relay], sink] = 0.2
        for step in range(steps):
            lead = (step // 12 + phase) % len(relays)
            prr[step, index[relays[lead]], sink] = 0.9
            prr[step, index[relays[(lead + 1) % len(relays)]], sink] = 0.7
    return FlockLabSkyTrace(
        timestamps=tuple(
            datetime(2019, int(month[-2:]), 1, tzinfo=timezone.utc)
            + timedelta(hours=2 * step) for step in range(steps)
        ),
        test_ids=tuple(range(steps)),
        node_ids=NODE_IDS,
        prr=prr,
        audit={"synthetic_fixture": True, "month": month},
    )


def _inputs():
    config, base = load_configs(CONFIG, ROOT)
    july = _trace(223, "2019-07")
    recipe, _ = fit_frozen_recipe(july, CrossMonthConfig())
    _, first, _ = _recipe_inputs(july, recipe, base)
    return july, config, base, recipe, first


def test_config_freezes_selected_feedback_grid_and_seeds() -> None:
    config, base = load_configs(CONFIG, ROOT)
    assert [(row.gamma, row.alpha) for row in config.parameters] == [
        (0.10, 0.0025), (0.20, 0.0100), (0.35, 0.0250)
    ]
    assert config.seeds == (9601, 9607, 9619, 9623, 9631, 9643)
    assert base.total_transmissions == 3264


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("policy", "parameter_candidates", [{"name": "slow_share", "gamma": 0.9, "alpha": 0.1}], "parameter"),
        ("policy", "reward_update", "full_information", "policy"),
        ("evaluation", "min_whole_reference_improvement", 0.0, "gate"),
        ("information_boundary", "counterfactual_mode_reward_visible", True, "information"),
    ],
)
def test_config_rejects_post_result_mutation(
    tmp_path: Path, section: str, field: str, value, match: str
) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutated = deepcopy(document)
    mutated[section][field] = value
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_configs(path, ROOT)


def test_exp3s_update_uses_only_selected_reward_and_identity() -> None:
    config, _ = load_configs(CONFIG, ROOT)
    parameters = config.parameters[1]
    weights = np.ones(2, dtype=np.float64)
    correct = _exp3s_update(
        weights, 0, 0.5, 0.8, parameters, wrong_identity=False
    )
    wrong = _exp3s_update(
        weights, 0, 0.5, 0.8, parameters, wrong_identity=True
    )
    assert correct[0] > correct[1]
    assert wrong[1] > wrong[0]
    assert correct.tolist() == pytest.approx(list(reversed(wrong.tolist())))


def test_mode_is_chosen_before_current_passive_outcome_but_future_state_changes() -> None:
    _, config, base, recipe, first = _inputs()
    trace = _trace(4, "2019-10")
    forced = (MODE_PASSIVE,) * 4
    left = roll_exp3s_modes(
        trace, recipe, first, base, config, parameters=config.parameters[0], seed=9601,
        forced_modes=forced,
    )
    changed = trace.prr.copy()
    relay = left.relay_rows[0][0]
    source = recipe.sources[0]
    changed[0, source, relay] = 1.0 - changed[0, source, relay]
    other_trace = FlockLabSkyTrace(
        trace.timestamps, trace.test_ids, trace.node_ids, changed, dict(trace.audit)
    )
    right = roll_exp3s_modes(
        other_trace, recipe, first, base, config, parameters=config.parameters[0], seed=9601,
        forced_modes=forced,
    )
    assert left.relay_rows[0] == right.relay_rows[0]
    assert left.losses[0] != right.losses[0]
    assert left.relay_rows[1:] != right.relay_rows[1:]


def test_both_modes_close_exact_work_and_probe_only_sees_paid_draws() -> None:
    _, config, base, recipe, first = _inputs()
    rollout = roll_exp3s_modes(
        _trace(4, "2019-11"), recipe, first, base, config,
        parameters=config.parameters[1], seed=9601,
        forced_modes=(MODE_PROBE, MODE_PASSIVE, MODE_PROBE, MODE_PASSIVE),
    )
    assert [row["probe_link_transmissions"] for row in rollout.work_rows] == [64, 0, 64, 0]
    assert [row["task_packet_link_attempts"] for row in rollout.work_rows] == [3136, 3200, 3136, 3200]
    assert {row["total_modeled_link_transmissions"] for row in rollout.work_rows} == {3264}
    assert rollout.probe_draw_sha256 != __import__("hashlib").sha256().hexdigest()


def test_wrong_identity_keeps_keyed_randomness_and_exact_work() -> None:
    _, config, base, recipe, first = _inputs()
    trace = _trace(24, "2019-12", 2)
    candidate = roll_exp3s_modes(
        trace, recipe, first, base, config, parameters=config.parameters[1], seed=9601
    )
    wrong = roll_exp3s_modes(
        trace, recipe, first, base, config, parameters=config.parameters[1], seed=9601,
        wrong_identity=True,
    )
    assert candidate.work_rows != () and wrong.work_rows != ()
    assert {row["total_modeled_link_transmissions"] for row in candidate.work_rows} == {3264}
    assert {row["total_modeled_link_transmissions"] for row in wrong.work_rows} == {3264}
    assert candidate.mode_draw_sha256 != wrong.mode_draw_sha256


def test_full_pilot_selects_on_july_and_preserves_consumed_denominators() -> None:
    july, config, base, _, _ = _inputs()
    result = run_exp3s_mode_pilot(
        july,
        {
            "2019-10": _trace(130, "2019-10"),
            "2019-11": _trace(108, "2019-11", 1),
            "2019-12": _trace(100, "2019-12", 2),
        },
        base,
        config,
    )
    assert result["selected_parameters"]["name"] in {
        "slow_share", "medium_share", "fast_share"
    }
    assert set(result["july_tune"]["parameters"]) == {
        "slow_share", "medium_share", "fast_share"
    }
    for month, expected in (("2019-10", 130), ("2019-11", 108), ("2019-12", 100)):
        row = result["months"][month]
        assert len(row["candidate_losses_by_test_seed_mean"]) == expected
        assert len(row["seed_rows"]) == 6
        assert row["checks"]["exact_total_work"] is True
    assert result["information_boundary"]["counterfactual_mode_reward_used"] is False
    assert result["information_boundary"]["january_or_later_opened"] is False
    json.dumps(result, sort_keys=True, allow_nan=False)


def test_dry_run_does_not_open_data_or_write(tmp_path: Path) -> None:
    output = tmp_path / "must-not-exist.json"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--data-root", str(tmp_path / "absent"),
         "--output-json", str(output)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["counterfactual_mode_reward"] is False
    assert payload["writes_output"] is False and not output.exists()
