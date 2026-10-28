import numpy as np

from autorole.data.casas_pendingrecord import receive_jobs
from autorole.data.casas_wire import encode_raw


def _job(node, delivery, blob=b"", audit=0):
    return (node, delivery, audit, audit, audit, audit, audit, audit, audit, blob, audit, audit, audit)


def _jobs(ticks, packets=(), offset=0):
    packet = {(node, delivery): blob for node, delivery, blob in packets}; out = []
    for tick in range(ticks):
        delivery = offset + tick
        out.extend(_job(node, delivery, packet.get((node, delivery), b"")) for node in sorted(((2*delivery) % 31, (2*delivery+1) % 31)))
    return out


def test_first_empty_source_marks_live_zeros_but_preserves_received_old_positive():
    jobs = _jobs(17, [(0, 0, encode_raw(0, 0, 7, 0))])
    # The later empty node-0 job infers zeros but cannot erase its old positive.
    out = receive_jobs(jobs, 17, 0)
    assert out["current_known"][0, 0] and out["observed_on"][0, 0] == 7
    assert out["current_known"][0, 1] and out["observed_on"][0, 1] == 0
    assert out["history_rolling_on"][16, 0] == 7 and out["history_known_fraction"][0, 0] == 1
    assert out["context_cache"].max() == 255 and out["context_source_age"].min() == 30


def test_delayed_preferred_record_does_not_infer_prefix_absence_and_policies_match():
    jobs = _jobs(2, [(0, 0, encode_raw(0, 0, 1, 0)), (2, 1, encode_raw(2, 0, 3, 0))])
    first = receive_jobs(jobs, 2, 0, policy="lifo")
    assert not first["current_known"][1, 2] and first["history_known_fraction"][1, 2] == .5
    for policy in ("newest_on", "newest_off"):
        other = receive_jobs(jobs, 2, 0, policy=policy)
        for key in ("observed_on", "current_known", "history_rolling_on", "history_known_fraction"):
            assert np.array_equal(first[key], other[key])


def test_audit_fields_and_future_jobs_cannot_change_receiver_output():
    jobs = _jobs(3, [(0, 0, encode_raw(0, 0, 65535, 1))])
    poisoned = [tuple(list(job[:2]) + [999999] * 7 + [job[9]] + [-1] * 3) for job in jobs]
    clean = receive_jobs(jobs, 3, 0)
    changed = receive_jobs(poisoned[:6], 3, 0)
    for key in clean: assert np.array_equal(clean[key], changed[key]) if isinstance(clean[key], np.ndarray) else clean[key] == changed[key]
    baseline = _jobs(4, [(0, 0, encode_raw(0, 0, 1, 0))])
    future = _jobs(4, [(0, 0, encode_raw(0, 0, 1, 0)), (4, 2, encode_raw(4, 2, 9, 0))])
    early, later = receive_jobs(baseline, 4, 0), receive_jobs(future, 4, 0)
    for key in ("observed_on", "current_known", "history_rolling_on", "history_known_fraction"):
        assert np.array_equal(early[key][:2], later[key][:2])


def test_window_expiry_and_u16_packet_are_retained_without_fifo_inference():
    jobs = _jobs(32, [(0, 0, encode_raw(0, 0, 65535, 2))])
    out = receive_jobs(jobs, 32, 0)
    assert out["history_rolling_on"][29, 0] == 65535
    assert out["history_rolling_on"][30, 0] == 0 and out["history_age_on"][30, 0] == 30


def test_sorted_wrap_and_split_offsets_do_not_import_pre_split_knowledge():
    wrapped = _jobs(16)
    assert [job[0] for job in wrapped[30:32]] == [0, 30]
    for offset in (43, 86400):
        out = receive_jobs(_jobs(1, offset=offset), 1, offset)
        selected = sorted(((2*offset) % 31, (2*offset+1) % 31))
        assert np.all(out["current_known"][0, selected]) and np.all(out["history_known_fraction"][0, selected] == np.float32(1))
        assert out["history_known_fraction"][0].sum() == 2
    node = (2*43) % 31
    bad = _jobs(1, [(node, 43, encode_raw(node, 42, 1, 0))], offset=43)
    with np.testing.assert_raises(ValueError): receive_jobs(bad, 1, 43)
