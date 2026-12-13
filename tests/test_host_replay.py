from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest

from autorole.export.host_replay import HostReplay, build_library, fixture_io, reference_replay
from autorole.export.integer_reference import IntegerAutoRoleReference


ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "firmware/nrf52840/generated/continuous_role_trajectory_v1/weights_autorole.h"


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    try:
        return HostReplay(build_library(tmp_path_factory.mktemp("host_replay") / "replay.so"))
    except RuntimeError as error:
        pytest.skip(str(error))


def test_host_replay_matches_tracked_fixture_and_reference(replay):
    inputs, expected = fixture_io()
    assert replay.replay(inputs) == expected
    assert reference_replay(inputs, IntegerAutoRoleReference.from_header(HEADER)) == expected


def test_host_replay_rejects_truncated_records(replay):
    inputs, _ = fixture_io()
    with pytest.raises(ValueError):
        replay.replay(inputs[:-1])
    with pytest.raises(TypeError):
        replay.replay(bytearray(inputs))


def test_host_replay_reset_age_and_valid_slots(replay):
    inputs, _ = fixture_io()
    first = bytearray(inputs[:75])
    first[6] = 1
    first[9] = 1
    first[10:12] = (256).to_bytes(2, "little")  # firmware retains low uint8.
    first[12:20] = bytes(range(8))
    changed = bytes(first) + inputs[75:150]
    actual = replay.replay(changed)
    expected = reference_replay(changed, IntegerAutoRoleReference.from_header(HEADER))
    assert actual == expected
    assert actual[42] == 1  # mailbox valid count
    assert actual[44] == 1  # reset event


def test_host_replay_serializes_instances_sharing_one_library(replay):
    inputs, expected = fixture_io()
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(replay.replay, [inputs] * 8)) == [expected] * 8


def test_dynamic_trajectory_gaps_high_ages_and_state_resets(replay):
    import random
    rng = random.Random(8081)
    rows = []
    for step in range(80):
        row = bytearray(rng.randbytes(75))
        row[6] = int(step in (5, 27, 46))
        row[8] = step % 2
        for slot in range(6):
            row[9 + slot * 11] = rng.randrange(2)
        rows.append(row)
    data = b"".join(rows)
    assert replay.replay(data) == reference_replay(data, IntegerAutoRoleReference.from_header(HEADER))
