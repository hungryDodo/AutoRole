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
from autorole.data.p1r_flocklab_belief_margin import (
    _ambiguity,
    load_configs,
    roll_belief_margin_probe,
    run_belief_margin_pilot,
)
from autorole.data.p1r_flocklab_cross_month import CrossMonthConfig, fit_frozen_recipe
from autorole.data.p1r_flocklab_persistent_probe import _recipe_inputs


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_belief_margin_probe_or_hold_consumed.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_belief_margin.py"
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
    pools, first, second = _recipe_inputs(july, recipe, base)
    return july, config, base, recipe, pools, first, second


def test_config_freezes_bounded_margin_rule_and_base() -> None:
    config, base = load_configs(CONFIG, ROOT)
    assert config.thresholds == (0.35, 0.50, 0.65)
    assert (config.minimum_age, config.maximum_age) == (2, 8)
    assert config.probe_seeds == (9403, 9413, 9419, 9421, 9431, 9433)
    assert sum(dict(base.uniform_allocation).values()) == 64


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("policy", "threshold_candidates", [0.5], "bounded policy"),
        ("policy", "minimum_refresh_age_steps", 1, "bounded policy"),
        ("evaluation", "min_whole_reference_improvement", 0.0, "gate"),
        ("information_boundary", "counterfactual_arm_feedback_visible", True, "information"),
    ],
)
def test_config_rejects_post_result_mutations(
    tmp_path: Path, section: str, field: str, value, match: str
) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutated = deepcopy(document)
    mutated[section][field] = value
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_configs(path, ROOT)


def test_ambiguity_is_permutation_invariant_and_bounded() -> None:
    _, _, _, recipe, pools, first, second = _inputs()
    value = _ambiguity(recipe.sources, pools, first, second)
    reversed_pools = {source: tuple(reversed(pool)) for source, pool in pools.items()}
    assert _ambiguity(recipe.sources, reversed_pools, first, second) == value
    assert 0 <= value <= 1


def test_policy_uses_only_held_state_until_legal_refresh() -> None:
    _, config, base, recipe, _, first, second = _inputs()
    left = _trace(5, "2019-10")
    got = roll_belief_margin_probe(
        left, recipe, first, second, base, config, threshold=0.50, seed=9403,
        forced_refresh_mask=(True, False, False, False, False),
    )
    changed = left.prr.copy()
    relay = dict(recipe.candidate_pools)[recipe.sources[0]][0]
    changed[2, relay, recipe.sink] = 1.0 - changed[2, relay, recipe.sink]
    right = FlockLabSkyTrace(
        left.timestamps, left.test_ids, left.node_ids, changed, dict(left.audit)
    )
    other = roll_belief_margin_probe(
        right, recipe, first, second, base, config, threshold=0.50, seed=9403,
        forced_refresh_mask=(True, False, False, False, False),
    )
    assert got.relay_rows == other.relay_rows
    assert got.losses[2] != other.losses[2]


def test_forced_ablation_replay_has_identical_schedule_draws_and_work() -> None:
    _, config, base, recipe, _, first, second = _inputs()
    trace = _trace(17, "2019-11", 1)
    candidate = roll_belief_margin_probe(
        trace, recipe, first, second, base, config, threshold=0.50, seed=9403
    )
    wrong = roll_belief_margin_probe(
        trace, recipe, first, second, base, config, threshold=0.50, seed=9403,
        forced_refresh_mask=candidate.refresh_mask, wrong_identity=True,
    )
    no_state = roll_belief_margin_probe(
        trace, recipe, first, second, base, config, threshold=0.50, seed=9403,
        forced_refresh_mask=candidate.refresh_mask, keep_persistence=False,
    )
    assert candidate.refresh_mask == wrong.refresh_mask == no_state.refresh_mask
    assert candidate.probe_draw_sha256 == wrong.probe_draw_sha256 == no_state.probe_draw_sha256
    assert candidate.work_rows == wrong.work_rows == no_state.work_rows
    assert {row["total_modeled_link_transmissions"] for row in candidate.work_rows} == {3264}


def test_full_pilot_keeps_threshold_selection_and_denominators_closed() -> None:
    july, config, base, _, _, _, _ = _inputs()
    result = run_belief_margin_pilot(
        july,
        {
            "2019-10": _trace(130, "2019-10"),
            "2019-11": _trace(108, "2019-11", 1),
            "2019-12": _trace(100, "2019-12", 2),
        },
        base,
        config,
    )
    assert result["selected_threshold"] in (0.35, 0.50, 0.65)
    assert set(result["july_tune"]["thresholds"]) == {"0.35", "0.5", "0.65"}
    for month, expected in (("2019-10", 130), ("2019-11", 108), ("2019-12", 100)):
        row = result["months"][month]
        assert len(row["candidate_losses_by_test_seed_mean"]) == expected
        assert len(row["seed_rows"]) == 6
        assert row["checks"]["exact_total_work"] is True
        assert row["checks"]["ablation_schedule_draw_work_equal"] is True
    json.dumps(result, sort_keys=True, allow_nan=False)
    assert result["information_boundary"]["january_or_later_opened"] is False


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
    assert payload["threshold_selection_data"] == "2019-07-tune-only"
    assert payload["january_or_later_opened"] is False
    assert payload["writes_output"] is False and not output.exists()
