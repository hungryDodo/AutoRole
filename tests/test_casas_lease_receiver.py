import numpy as np
import pytest

from autorole.data.casas_lease_receiver import PaidReceiver, decode_control, encode_control
from autorole.data.casas_wire import encode_raw


def _job(node, tick, blob=b"", audit=0):
    return (node, tick, audit, audit, audit, audit, audit, audit, audit, blob, audit, audit, audit)


def test_initial_and_literal_paid_timeline():
    receiver = PaidReceiver(); initial = receiver.snapshot()
    assert not initial["current_known"].any() and initial["history_age_on"].min() == 30
    out = receiver.step([_job(2, 0, encode_raw(2, 0, 5, 1)), _job(9, 0)])
    assert out["observed_on"][0, 2] == 5 and out["current_known"][0, 9]
    out = receiver.step([])
    assert not out["current_known"][0, 2] and out["history_rolling_on"][0, 2] == 5


def test_delayed_lower_bound_empty_knownness_and_control_only_silence():
    receiver = PaidReceiver(); receiver.step([_job(5, 0), _job(7, 0)])
    out = receiver.step([_job(1, 1, encode_raw(1, 0, 4, 0)), _job(7, 1)])
    assert not out["current_known"][0, 1] and out["history_rolling_on"][0, 1] == 4
    silent = PaidReceiver(); silent.step([])
    assert not silent.snapshot()["current_known"].any()
    assert decode_control(encode_control(8, 1)) == (8, 1)


def test_audit_future_clone_and_invalid_packet_do_not_mutate():
    receiver = PaidReceiver(); jobs = [_job(3, 0, encode_raw(3, 0, 1, 0)), _job(8, 0)]
    poisoned = [tuple(list(job[:2]) + [999] * 7 + [job[9]] + [-2] * 3) for job in jobs]
    assert np.array_equal(receiver.clone().step(jobs)["observed_on"], receiver.clone().step(poisoned)["observed_on"])
    clone = receiver.clone(); clone.step(jobs); assert receiver.next_tick == 0 and clone.next_tick == 1
    before = receiver.snapshot()
    with pytest.raises(ValueError): receiver.step([_job(3, 0, encode_raw(3, 1, 1, 0)), _job(8, 0)])
    assert receiver.next_tick == 0 and np.array_equal(before["current_known"], receiver.snapshot()["current_known"])


def test_control_padding_and_job_validation():
    bad = bytearray(encode_control(4, 0)); bad[5] |= 0x80
    with pytest.raises(ValueError): decode_control(bad)
    with pytest.raises(ValueError): PaidReceiver(43).step([_job(2, 43, encode_raw(2, 42, 1, 0)), _job(5, 43)])
    with pytest.raises(ValueError): PaidReceiver().step([_job(8, 0), _job(3, 0)])
    receiver = PaidReceiver(2**32-1)
    with pytest.raises(ValueError, match='overflows'): receiver.step([])
    assert receiver.next_tick == 2**32-1
