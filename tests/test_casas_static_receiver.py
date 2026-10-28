import numpy as np
import pytest

from autorole.data.casas_static_receiver import receive_jobs
from autorole.data.casas_wire import encode_raw


PAIR = (3, 17)


def _job(node, delivery, blob=b"", audit=0):
    return (node, delivery, audit, audit, audit, audit, audit, audit, audit, blob, audit, audit, audit)


def _jobs(ticks, offset=0, packets=()):
    payload = {(node, tick): blob for node, tick, blob in packets}
    return [job for local in range(ticks) for job in (_job(node, offset + local, payload.get((node, offset + local), b"")) for node in PAIR)]


def test_selected_empty_and_current_raw_are_exact_and_unselected_stay_unknown():
    jobs = _jobs(3, packets=[(3, 0, encode_raw(3, 0, 7, 2))])
    out = receive_jobs(jobs, 3, 0, PAIR)
    assert out["current_known"][0, 3] and out["observed_on"][0, 3] == 7
    assert out["current_known"][0, 17] and out["observed_on"][0, 17] == 0
    assert out["history_rolling_on"][2, 3] == 7 and out["history_age_on"][2, 3] == 2
    assert not out["current_known"][:, 0].any() and not out["history_known_fraction"][:, 0].any()


def test_reset_offsets_wrap_audit_and_future_poison_are_causal():
    for offset in (43, 86400):
        out = receive_jobs(_jobs(1, offset), 1, offset, PAIR)
        assert np.all(out["current_known"][0, PAIR]) and np.all(out["history_known_fraction"][0, PAIR] == np.float32(1))
        wrapped = receive_jobs(_jobs(31, offset), 31, offset, PAIR)
        assert np.all(wrapped["history_known_fraction"][30, PAIR] == np.float32(1)) and not wrapped["current_known"][:, 0].any()
    raw = _jobs(3, packets=[(3, 0, encode_raw(3, 0, 1, 0))])
    poison = [tuple(list(job[:2]) + [999999] * 7 + [job[9]] + [-1] * 3) for job in raw]
    clean, changed = receive_jobs(raw, 3, 0, PAIR), receive_jobs(poison, 3, 0, PAIR)
    for key in ("observed_on", "current_known", "history_rolling_on", "history_known_fraction"): assert np.array_equal(clean[key], changed[key])
    future = _jobs(4, packets=[(3, 0, encode_raw(3, 0, 1, 0)), (17, 2, encode_raw(17, 2, 9, 0))])
    later = receive_jobs(future, 4, 0, PAIR)
    assert np.array_equal(clean["observed_on"][:2], later["observed_on"][:2])


def test_delayed_raw_has_no_fifo_prefix_and_invalid_provisioning_rejected():
    delayed = _jobs(2, packets=[(3, 1, encode_raw(3, 0, 4, 0))])
    out = receive_jobs(delayed, 2, 0, PAIR)
    assert not out["current_known"][1, 3] and out["history_known_fraction"][1, 3] == np.float32(.5)
    assert out["history_rolling_on"][1, 3] == 4
    with pytest.raises(ValueError): receive_jobs(_jobs(1, 43, [(3, 43, encode_raw(3, 42, 1, 0))]), 1, 43, PAIR)
    with pytest.raises(ValueError): receive_jobs(_jobs(1), 1, 0, (17, 3))
    with pytest.raises(ValueError): receive_jobs(_jobs(1) + [_job(3, 0)], 1, 0, PAIR)
