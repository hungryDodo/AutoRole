from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_a_optimal_contract import (
    load_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_schedule import (
    AOptimalReporterSchedule,
    AOptimalScheduleSpec,
    build_a_optimal_schedule,
)
from autorole.experiment.persistent_signed_kernel_filter_decoder import (
    build_kernel_geometry,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_public_kernel_world,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT
    / "configs/experiments/persistent_signed_public_a_optimal_kernel_train_v1.json"
)


def _schedule(index: int = 0) -> AOptimalReporterSchedule:
    contract = load_a_optimal_contract(CONFIG)
    case = (contract.fit_cases + contract.screen_cases)[index]
    world, _graph, _tree, _roster = build_public_kernel_world(contract, case)
    geometry = build_kernel_geometry(contract, contract.candidates[0], world)
    return build_a_optimal_schedule(geometry, contract.schedule_spec)


def test_fixed_point_schedule_is_deterministic_and_exactly_frozen() -> None:
    first = _schedule(0)
    second = _schedule(0)
    assert first == second
    assert first.schedule_sha256 == (
        "8f3ad2be82aa70e14ff156f292995317379d3d161bae6132dd085053534a296d"
    )
    assert first.reporter_sets == (
        (4, 11, 13, 17),
        (7, 8, 15, 18),
        (5, 6, 9, 19),
        (1, 10, 12, 14),
        (2, 3, 4, 16),
        (7, 11, 13, 17),
        (5, 8, 15, 18),
        (1, 6, 9, 19),
    )
    assert set(node for row in first.reporter_sets for node in row) == set(range(1, 20))
    assert first.work.runtime_table_bytes == 32
    assert first.work.runtime_membership_lookups == 160


def test_all_frozen_public_geometries_have_unique_valid_tables() -> None:
    schedules = tuple(_schedule(index) for index in range(8))
    assert len({row.coordinate_sha256 for row in schedules}) == 8
    assert len({row.schedule_sha256 for row in schedules}) == 8
    assert all(
        len(reporters) == 4
        and tuple(sorted(reporters)) == reporters
        and 0 not in reporters
        for schedule in schedules
        for reporters in schedule.reporter_sets
    )


def test_schedule_hash_binds_constants_and_reporter_table() -> None:
    schedule = _schedule(0)
    with pytest.raises(ValueError, match="schedule SHA differs"):
        replace(
            schedule,
            reporter_sets=((1, 2, 3, 4),) + schedule.reporter_sets[1:],
        )
    with pytest.raises(ValueError, match="constants differ"):
        AOptimalScheduleSpec(process_noise_q12_per_step=127)


def test_node_membership_is_epoch_local_and_fail_closed() -> None:
    schedule = _schedule(0)
    assert schedule.is_reporter(4, 0)
    assert not schedule.is_reporter(4, 1)
    with pytest.raises(ValueError, match="epoch"):
        schedule.reporters(8)
    with pytest.raises(ValueError, match="node"):
        schedule.is_reporter(20, 0)
