import ast

import numpy as np
import pytest

from autorole.data.casas_direct import simulate_direct


def _counts(ticks=35):
    return np.zeros((ticks, 31), np.uint16), np.zeros((ticks, 31), np.uint16)


def test_fifo_certifies_only_prefix_while_lifo_hides_old_gap():
    on, off = _counts(); on[3, 0] = 1; on[5, 0] = 2
    # At a later node-0 grant, FIFO exposes the old record and its quiet prefix;
    # LIFO exposes the newer record but cannot make source tick 0--4 known.
    fifo = simulate_direct(on, off, kind="fifo"); lifo = simulate_direct(on, off, kind="lifo")
    # Node 0 is next granted at delivery tick 15.  FIFO's first record proves
    # the preceding gap; LIFO delivers the newer record alone.
    assert fifo["history_known_fraction"][15, 0] > lifo["history_known_fraction"][15, 0]


def test_fifo_prefix_and_empty_silence_preserve_received_positive_cells():
    on, off = _counts(); on[2, 0] = 3
    got = simulate_direct(on, off, kind="fifo")
    # The first delivery at 15 knows tick 2's positive and zeros only unknown
    # prefix cells.  The subsequent empty grant must not erase that positive.
    assert got["history_rolling_on"][15, 0] >= 3
    assert got["history_rolling_on"][31, 0] >= 3


def test_expiry_and_capacity_are_explicit_not_budget_drops():
    on, off = _counts(90); on[:, 0] = 1
    got = simulate_direct(on, off, kind="lifo")
    assert got["queue_peak"] <= 30 and got["expired_record_count"] > 0
    assert got["expired_records"].shape[1] == 5


def test_future_poison_does_not_change_prior_receiver_rows():
    on, off = _counts(); base = simulate_direct(on, off, kind="fifo")
    on[30, 7] = 9; poisoned = simulate_direct(on, off, kind="fifo")
    for key in ("observed_on", "current_known", "history_rolling_on"):
        assert np.array_equal(base[key][:30], poisoned[key][:30])


def test_known_current_cells_agree_with_exogenous_counts_only_in_test():
    on, off = _counts(); on[2, 3] = 4; off[3, 3] = 5
    for arm in ("raw_k2", "full_current", "full_history", "fifo", "lifo", "history_k1"):
        got = simulate_direct(on, off, kind=arm); known = got["current_known"]
        assert np.array_equal(got["observed_on"][known], on[known])
        assert np.array_equal(got["observed_off"][known], off[known])


def test_offset_raw_fallback_history_staleness_and_reset_contracts():
    on, off = _counts(); on[0, 14] = 99
    raw = simulate_direct(on, off, tick_offset=7, kind="raw_k2")
    hist = simulate_direct(on, off, kind="history_k1")
    assert raw["context_cache"].dtype == np.uint8 and raw["context_source_age"].max() <= 30
    assert raw["source_ticks"].tolist() == [7] and raw["tx_bytes_per_tick"][0] == 9
    assert hist["history_known_fraction"][0].sum() == 1
    assert hist["history_source_age"][0].max() == 30
    assert hist["history_source_age"][1, 0] == 1


def test_full_history_reuses_full_current_raw_push_stream_and_adds_history():
    on, off = _counts(); on[0, 0] = 99; off[1, 2] = 3
    current = simulate_direct(on, off, kind="full_current")
    history = simulate_direct(on, off, kind="full_history")
    for key in ("streams", "offsets", "coords", "source_ticks", "tx_bytes_per_tick"):
        assert np.array_equal(current[key], history[key]) if key != "streams" else current[key] == history[key]
    assert "history_rolling_on" in history and "history_rolling_on" not in current


def test_full_push_rejects_a_bad_raw_decoder(monkeypatch):
    on, off = _counts(); on[0, 0] = 1
    monkeypatch.setattr("autorole.data.casas_direct.decode_raw", lambda packet: (0, 0, 0, 0))
    with pytest.raises(ValueError, match="raw codec"):
        simulate_direct(on, off, kind="full_current")


def test_module_has_no_annotation_or_exogenous_runtime_parameter():
    tree = ast.parse(open("src/autorole/data/casas_direct.py", encoding="utf8").read())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "simulate_direct")
    assert [arg.arg for arg in fn.args.args] == ["on", "off", "tick_offset", "kind"]
