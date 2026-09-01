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
from autorole.data.p1r_flocklab_paid_probe import (
    _candidate_work,
    _probe_uniforms,
    load_paid_probe_config,
    roll_paid_second_hop_probe,
    run_paid_probe_frontier,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/flocklab_paid_second_hop_probe_frontier_consumed.yaml"
SCRIPT = ROOT / "scripts/data/run_p1r_flocklab_paid_probe.py"
NODE_IDS = (1, 2, 3, 4, 6, 8, 10, 11, 13, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 32, 33)
SINK_NODE_ID = 10
SOURCE_NODE_IDS = (1, 2, 4, 6, 8, 13, 15, 16, 17, 19, 20, 22, 24, 27, 28, 33)
POOLS_BY_SOURCE_NODE_ID = {
    1: (3, 15, 2),
    2: (3, 15, 32),
    4: (3, 15, 32),
    6: (3, 23, 15),
    8: (3, 15, 32),
    13: (25, 11, 26),
    15: (32, 3, 1),
    16: (3, 23, 20),
    17: (25, 23, 11),
    19: (26, 25, 23),
    20: (26, 25, 23),
    22: (3, 23, 20),
    24: (23, 26, 20),
    27: (23, 3, 20),
    28: (3, 23, 25),
    33: (3, 32, 15),
}


def _trace(steps: int, month: str, phase: int = 0) -> FlockLabSkyTrace:
    count = len(NODE_IDS)
    prr = np.full((steps, count, count), 0.15, dtype=np.float64)
    prr[:, np.arange(count), np.arange(count)] = 1.0
    index = {node_id: offset for offset, node_id in enumerate(NODE_IDS)}
    sink = index[SINK_NODE_ID]
    relay_node_ids = sorted(
        {relay for pool in POOLS_BY_SOURCE_NODE_ID.values() for relay in pool}
    )
    # Make the synthetic July fit select the same public source/pool identities as
    # the frozen real-data recipe.  Only those 16 sources have a >=0.5 two-hop
    # path; the remaining nodes cannot accidentally create a competing sink.
    for relay_node_id in relay_node_ids:
        prr[:, index[relay_node_id], sink] = 0.5
    for source_node_id, pool in POOLS_BY_SOURCE_NODE_ID.items():
        for relay_node_id in pool:
            prr[:, index[source_node_id], index[relay_node_id]] = 1.0
    if month != "2019-07":
        for relay_node_id in relay_node_ids:
            prr[:, index[relay_node_id], sink] = 0.2
        for time in range(steps):
            first = relay_node_ids[(time // 20 + phase) % len(relay_node_ids)]
            second = relay_node_ids[(time // 20 + phase + 1) % len(relay_node_ids)]
            prr[time, index[first], sink] = 0.9
            prr[time, index[second], sink] = 0.7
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


def _recipe_and_means():
    july = _trace(223, "2019-07")
    recipe, _ = fit_frozen_recipe(july, CrossMonthConfig())
    assert july.node_ids[recipe.sink] == SINK_NODE_ID
    assert tuple(july.node_ids[source] for source in recipe.sources) == SOURCE_NODE_IDS
    pools = dict(recipe.candidate_pools)
    means = {
        (source, relay): float(july.prr[:74, source, relay].mean())
        for source in recipe.sources
        for relay in pools[source]
    }
    return july, recipe, means


def test_config_freezes_bounded_frontier_work_and_probe_seeds() -> None:
    config = load_paid_probe_config(CONFIG)
    assert config.probe_packets == (4, 8, 16, 32)
    assert config.probe_seeds == (9101, 9109, 9127, 9133, 9151, 9173)
    assert config.probe_relay_node_ids == (1, 2, 3, 11, 15, 20, 23, 25, 26, 32)
    assert config.baseline_total_link_transmissions == 3264


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("probe", "prior_alpha", 0.5, "recipe, probe, or work"),
        ("probe", "packets_per_relay_frontier", [16], "recipe, probe, or work"),
        ("evaluation", "min_seed_wins", 1, "gate changed"),
        ("work", "baseline_total_link_transmissions_per_test", 999, "recipe, probe, or work"),
        ("information_boundary", "deployment_claim", True, "information boundary"),
    ],
)
def test_config_rejects_post_result_choice(
    tmp_path: Path, section: str, field: str, value, match: str
) -> None:
    document = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutated = deepcopy(document)
    mutated[section][field] = value
    path = tmp_path / "mutated.yaml"
    path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_paid_probe_config(path)


def test_probe_draws_are_keyed_and_nested_across_budgets() -> None:
    four = _probe_uniforms(9101, "2019-10", 7, 23, 32)[:4]
    thirty_two = _probe_uniforms(9101, "2019-10", 7, 23, 32)
    assert np.array_equal(four, thirty_two[:4])
    assert not np.array_equal(
        thirty_two,
        _probe_uniforms(9109, "2019-10", 7, 23, 32),
    )


def test_each_probe_budget_exactly_trades_task_capacity_for_probe_work() -> None:
    config = load_paid_probe_config(CONFIG)
    expected_packets = {4: 98, 8: 97, 16: 95, 32: 90}
    for probes, packets in expected_packets.items():
        work, got = _candidate_work(16, 10, probes, config)
        assert got == packets
        assert work["total_modeled_link_transmissions"] == 3264
        assert sum(
            value for key, value in work.items()
            if key != "total_modeled_link_transmissions"
        ) == 3264


def test_current_first_hop_cannot_change_probe_based_same_cut_action() -> None:
    _, recipe, means = _recipe_and_means()
    left = _trace(8, "2019-10")
    right_prr = left.prr.copy()
    source = recipe.sources[0]
    relay = dict(recipe.candidate_pools)[source][0]
    right_prr[0, source, relay] = 1.0 - right_prr[0, source, relay]
    right = FlockLabSkyTrace(
        left.timestamps, left.test_ids, left.node_ids, right_prr, dict(left.audit)
    )
    config = load_paid_probe_config(CONFIG)
    got_left = roll_paid_second_hop_probe(
        left, recipe, means, config, probe_packets=16, seed=9101
    )
    got_right = roll_paid_second_hop_probe(
        right, recipe, means, config, probe_packets=16, seed=9101
    )
    assert got_left.relay_rows == got_right.relay_rows
    assert got_left.losses[0] != got_right.losses[0]


def test_wrong_identity_reuses_exact_physical_probe_draws_and_work() -> None:
    _, recipe, means = _recipe_and_means()
    trace = _trace(12, "2019-10", 1)
    config = load_paid_probe_config(CONFIG)
    correct = roll_paid_second_hop_probe(
        trace, recipe, means, config, probe_packets=16, seed=9101
    )
    wrong = roll_paid_second_hop_probe(
        trace,
        recipe,
        means,
        config,
        probe_packets=16,
        seed=9101,
        wrong_identity=True,
    )
    assert correct.probe_draw_sha256 == wrong.probe_draw_sha256
    assert correct.work == wrong.work
    assert correct.relay_rows != wrong.relay_rows


def test_frontier_has_full_denominators_and_no_fresh_access() -> None:
    result = run_paid_probe_frontier(
        _trace(223, "2019-07"),
        {
            "2019-10": _trace(130, "2019-10", 0),
            "2019-11": _trace(108, "2019-11", 1),
            "2019-12": _trace(100, "2019-12", 0),
        },
        load_paid_probe_config(CONFIG),
    )
    assert tuple(result["budgets"]) == ("4", "8", "16", "32")
    for budget in result["budgets"].values():
        assert budget["candidate_work"]["total_modeled_link_transmissions"] == 3264
        assert budget["baseline_work"]["total_modeled_link_transmissions"] == 3264
        for month, expected in (("2019-10", 130), ("2019-11", 108), ("2019-12", 100)):
            row = budget["months"][month]
            assert len(row["candidate_losses_by_test_seed_mean"]) == expected
            assert len(row["seed_rows"]) == 6
    boundary = result["information_boundary"]
    assert boundary["current_source_to_relay_used"] is False
    assert boundary["exact_current_second_hop_ceiling_admission_eligible"] is False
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
    assert payload["probe_packets"] == [4, 8, 16, 32]
    assert payload["fixed_total_link_transmissions"] == 3264
    assert payload["january_or_later_opened"] is False
    assert payload["writes_output"] is False and not output.exists()
