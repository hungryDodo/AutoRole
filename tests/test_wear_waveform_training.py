"""Source-free sealed waveform optimizer and recovery checks; eight unit updates."""
import copy

import numpy as np
import pytest

from autorole.models.wear_waveform_training import advance_training, initialize_training


def data():
    q = np.zeros((12, 100, 4), dtype=np.int8)
    q[..., :3] = np.arange(12 * 100 * 3).reshape(12, 100, 3) % 127 - 63
    q[..., 3] = 127
    return q, np.arange(12, dtype=np.int64) % 7, np.arange(12, dtype=np.int64) % 3


def equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], np.ndarray):
            assert np.array_equal(a[key], b[key]), key
        elif isinstance(a[key], list):
            assert all(np.array_equal(x, y) for x, y in zip(a[key], b[key])), key
        else:
            assert a[key] == b[key], key


def test_four_update_resume_and_zero_advance():
    q, y, ids = data()
    a = initialize_training(q, y, ids, 17)
    b = copy.deepcopy(a)
    advance_training(b, q, y, ids, 0)
    equal(a, b)
    advance_training(a, q, y, ids, 4)
    advance_training(b, q, y, ids, 1)
    b = copy.deepcopy(b)
    advance_training(b, q, y, ids, 3)
    assert a["step"] == b["step"] == 4  # Four continuous plus four resumed updates.
    equal(a, b)


def test_data_state_and_rng_mutations_rejected_before_updates():
    q, y, ids = data()
    for kind in ("q", "labels", "ids", "weights", "params", "momentdtype", "velocity", "step", "rng", "config", "extra"):
        state = initialize_training(q, y, ids, 17)
        qq, yy, ii = q.copy(), y.copy(), ids.copy()
        if kind == "q": qq[0, 0, 0] += 1
        elif kind == "labels": yy[0] = 18
        elif kind == "ids": ii[0] = 99
        elif kind == "weights": state["weights"][0] += .1
        elif kind == "params": state["params"][0][0, 0, 0] += .1
        elif kind == "momentdtype": state["moments"][0] = state["moments"][0].astype(np.float32)
        elif kind == "velocity": state["velocity"][0][0, 0, 0] = -1
        elif kind == "step": state["step"] = 1
        elif kind == "rng": state["rng_state"]["state"]["state"] += 1
        elif kind == "config": state["config"]["batch_size"] = 33
        else: state["unsealed_extra"] = 1
        before = copy.deepcopy(state)
        with pytest.raises(ValueError): advance_training(state, qq, yy, ii, 1)
        equal(state, before)


def test_invalid_inputs_and_update_bounds():
    q, y, ids = data()
    for qq, yy, ii, seed in ((q.astype(np.float32), y, ids, 17), (q[:, :99], y, ids, 17),
                             (q, y + 19, ids, 17), (q, y, ids[:-1], 17), (q, y, ids, True)):
        with pytest.raises(ValueError): initialize_training(qq, yy, ii, seed)
    for value in (-1, 501, True):
        state = initialize_training(q, y, ids, 17)
        with pytest.raises(ValueError): advance_training(state, q, y, ids, value)
        assert state["step"] == 0
    assert not any(isinstance(v, np.ndarray) and v.shape == q.shape for v in state.values())
