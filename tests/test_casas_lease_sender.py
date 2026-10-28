import numpy as np
import pytest

from autorole.data.casas_lease_sender import PendingSender
from autorole.data.casas_wire import encode_raw


def counts():
    return np.zeros(31, np.uint16), np.zeros(31, np.uint16)


@pytest.mark.parametrize('offset', [43, 86400])
def test_literal_selected_source_set_and_offsets(offset):
    sender = PendingSender(offset); on, off = counts(); on[2], off[7] = 3, 9
    got = sender.step(on, off, (2, 7))
    assert got['expired'] == [] and got['slot_tests'] == 2 and got['tx_bytes'] == 12
    assert got['jobs'] == [(2, offset, 3, 0, 0, 30, 3, 0, 0, encode_raw(2, offset, 3, 0), 1, 0, 0),
                           (7, offset, 0, 9, 30, 0, 0, 9, 0, encode_raw(7, offset, 0, 9), 1, 0, 0)]


def test_control_only_ticks_preserve_pending_then_expire_without_empty_jobs():
    sender = PendingSender(43); on, off = counts(); on[5] = 4
    assert sender.step(on, off, ())['jobs'] == []
    for _ in range(29):
        on, off = counts(); assert sender.step(on, off, ())['jobs'] == []
    on, off = counts(); got = sender.step(on, off, ())
    assert got['expired'] == [(5, 43, 4, 0, 73)] and got['slot_tests'] == got['tx_bytes'] == 0
    assert len(sender.snapshot()['final_bytes']) == 31 * 139 and sender.snapshot()['next_tick'] == 74


def test_bad_queries_do_not_mutate_clone_and_full_u16_escape_is_not_capped():
    sender = PendingSender(); on, off = counts(); on[2], off[7] = 65535, 65535
    before = sender.snapshot()
    with pytest.raises(ValueError): sender.step(on, off, (2, 2))
    assert sender.snapshot() == before
    clone = sender.clone(); got = clone.step(on, off, (2, 7))
    assert got['tx_bytes'] == 18 and all(len(job[9]) == 9 for job in got['jobs'])
    assert sender.snapshot() == before and clone.snapshot() != before


def test_validation_and_uint32_overflow_are_pre_mutation():
    sender = PendingSender(2**32-1); on, off = counts(); before = sender.snapshot()
    with pytest.raises(ValueError, match='overflows'): sender.step(on, off, ())
    assert sender.snapshot() == before
    sender = PendingSender(); on, off = counts(); on[0] = 1
    with pytest.raises(ValueError): sender.step(on, off, [0, 1])
    assert sender.snapshot()['next_tick'] == 0
