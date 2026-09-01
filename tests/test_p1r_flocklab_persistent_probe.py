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
from autorole.data.p1r_flocklab_persistent_probe import (
    _recipe_inputs,
    load_persistent_probe_config,
    roll_persistent_probe,
    run_persistent_probe_pilot,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_persistent_periodic_probe_consumed.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_persistent_probe.py"
NODE_IDS = (1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 32, 33)
SINK_NODE_ID = 10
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
    sink = index[SINK_NODE_ID]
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
    timestamps = tuple(
        datetime(2019, int(month[-2:]), 1, tzinfo=timezone.utc)
        + timedelta(hours=2 * step)
        for step in range(steps)
    )
    return FlockLabSkyTrace(
        timestamps=timestamps,
        test_ids=tuple(range(steps)),
        node_ids=NODE_IDS,
        prr=prr,
        audit={"synthetic_fixture": True, "month": month},
    )


def _inputs():
    july = _trace(223, "2019-07")
    config = load_persistent_probe_config(CONFIG)
    recipe, _ = fit_frozen_recipe(july, CrossMonthConfig())
    pools, first, second = _recipe_inputs(july, recipe, config)
    return july, config, recipe, pools, first, second


def test_config_freezes_structural_allocation_and_july_only_cadence_selection() -> None:
    config = load_persistent_probe_config(CONFIG)
    assert config.cadence_candidates == (1, 2, 4, 8)
    assert config.probe_seeds == (9203, 9209, 9221, 9227, 9239, 9241)
    assert sum(dict(config.weighted_allocation).values()) == 64
    assert dict(config.weighted_allocation)[3] == 15
    assert sum(dict(config.uniform_allocation).values()) == 64


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("probe", "cadence_candidates", [1, 4], "bounded selection"),
        ("probe", "incidence_weighted_allocation", {1: 64}, "allocation"),
        ("work", "refresh_task_packets_per_source", 99, "work"),
        ("evaluation", "min_existing_improvement", 0.0, "gate"),
        ("information_boundary", "current_unprobed_link_visible", True, "information"),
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
        load_persistent_probe_config(path)


def test_refresh_and_hold_steps_close_exact_work_and_task_capacity() -> None:
    _, config, recipe, _, first, second = _inputs()
    rollout = roll_persistent_probe(
        _trace(9, "2019-10"), recipe, first, second, config, cadence=4, seed=9203
    )
    assert [row["probe_link_transmissions"] for row in rollout.work_rows] == [64, 0, 0, 0, 64, 0, 0, 0, 64]
    assert [row["task_packet_link_attempts"] for row in rollout.work_rows] == [3136, 3200, 3200, 3200, 3136, 3200, 3200, 3200, 3136]
    assert {row["total_modeled_link_transmissions"] for row in rollout.work_rows} == {3264}
    assert {row["dummy_link_transmissions"] for row in rollout.work_rows} == {0}


def test_unprobed_current_change_cannot_change_held_same_cut_action() -> None:
    _, config, recipe, _, first, second = _inputs()
    left = _trace(4, "2019-10")
    changed = left.prr.copy()
    relay = dict(recipe.candidate_pools)[recipe.sources[0]][0]
    changed[1, relay, recipe.sink] = 1.0 - changed[1, relay, recipe.sink]
    right = FlockLabSkyTrace(
        left.timestamps, left.test_ids, left.node_ids, changed, dict(left.audit)
    )
    got_left = roll_persistent_probe(
        left, recipe, first, second, config, cadence=4, seed=9203
    )
    got_right = roll_persistent_probe(
        right, recipe, first, second, config, cadence=4, seed=9203
    )
    assert got_left.relay_rows == got_right.relay_rows
    assert got_left.losses[1] != got_right.losses[1]


def test_ablations_preserve_probe_draws_and_exact_work_schedule() -> None:
    _, config, recipe, _, first, second = _inputs()
    trace = _trace(17, "2019-11", 1)
    candidate = roll_persistent_probe(
        trace, recipe, first, second, config, cadence=4, seed=9203
    )
    wrong = roll_persistent_probe(
        trace, recipe, first, second, config, cadence=4, seed=9203,
        wrong_identity=True,
    )
    no_state = roll_persistent_probe(
        trace, recipe, first, second, config, cadence=4, seed=9203,
        keep_persistence=False,
    )
    assert candidate.probe_draw_sha256 == wrong.probe_draw_sha256 == no_state.probe_draw_sha256
    assert candidate.work_rows == wrong.work_rows == no_state.work_rows
    assert candidate.relay_rows != wrong.relay_rows


def test_full_pilot_has_frozen_tune_choice_and_complete_consumed_denominators() -> None:
    july = _trace(223, "2019-07")
    traces = {
        "2019-10": _trace(130, "2019-10", 0),
        "2019-11": _trace(108, "2019-11", 1),
        "2019-12": _trace(100, "2019-12", 2),
    }
    result = run_persistent_probe_pilot(
        july, traces, load_persistent_probe_config(CONFIG)
    )
    assert result["selected_cadence"] in (1, 2, 4, 8)
    assert set(result["july_tune"]["cadences"]) == {"1", "2", "4", "8"}
    for month, expected in (("2019-10", 130), ("2019-11", 108), ("2019-12", 100)):
        row = result["months"][month]
        assert len(row["candidate_losses_by_test_seed_mean"]) == expected
        assert len(row["seed_rows"]) == 6
        assert row["checks"]["exact_total_work"] is True
        assert row["checks"]["ablation_schedule_equal"] is True
    assert result["information_boundary"]["january_or_later_opened"] is False
    json.dumps(result, sort_keys=True, allow_nan=False)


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
    assert payload["cadence_selection_data"] == "2019-07-tune-only"
    assert payload["fixed_total_link_transmissions"] == 3264
    assert payload["january_or_later_opened"] is False
    assert payload["writes_output"] is False and not output.exists()
