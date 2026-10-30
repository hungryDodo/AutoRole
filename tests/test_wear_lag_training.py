"""Source-free sealed lag optimizer checks; four unit optimizer updates."""
import copy
import pickle
import subprocess

import numpy as np
import pytest

from autorole.models.wear_lag_training import advance_training, initialize_training


def data():
    q = (np.arange(12 * 25).reshape(12, 25) % 255 - 127).astype(np.int8)
    return q, np.arange(12, dtype=np.int64) % 7, np.arange(12, dtype=np.int64) % 3


def same(left, right):
    assert left.keys() == right.keys()
    for key in left:
        if isinstance(left[key], np.ndarray):
            assert np.array_equal(left[key], right[key]), key
        elif isinstance(left[key], list):
            assert all(np.array_equal(a, b) for a, b in zip(left[key], right[key])), key
        else:
            assert left[key] == right[key], key


def test_resume_through_serialized_state_and_zero_advance_are_exact():
    q, y, ids = data()
    continuous = initialize_training(q, y, ids, 17)
    resumed = copy.deepcopy(continuous)
    advance_training(resumed, q, y, ids, 0)
    same(continuous, resumed)
    advance_training(continuous, q, y, ids, 2)
    resumed = pickle.loads(pickle.dumps(resumed))
    advance_training(resumed, q, y, ids, 1)
    advance_training(resumed, q, y, ids, 1)
    same(continuous, resumed)


def test_seal_rejects_state_caller_and_type_tampering_before_mutation():
    q, y, ids = data()
    for kind in ("q", "labels", "ids", "weights", "params", "momentdtype", "velocity",
                 "rng", "config", "extra", "seal"):
        state = initialize_training(q, y, ids, 17)
        qq, yy, ii = q.copy(), y.copy(), ids.copy()
        if kind == "q": qq[0, 0] += 1
        elif kind == "labels": yy[0] = 18
        elif kind == "ids": ii[0] = 99
        elif kind == "weights": state["weights"][0] += .1
        elif kind == "params": state["params"][0][0, 0] += .1
        elif kind == "momentdtype": state["moments"][0] = state["moments"][0].astype(np.float32)
        elif kind == "velocity": state["velocity"][0][0, 0] = -1
        elif kind == "rng": state["rng_state"]["state"]["state"] += 1
        elif kind == "config": state["config"]["batch_size"] = 33
        elif kind == "extra": state["unsealed_extra"] = 1
        else: state["state_sha256"] = "0" * 64
        before = copy.deepcopy(state)
        with pytest.raises(ValueError):
            advance_training(state, qq, yy, ii, 1)
        same(state, before)


def test_boundaries_are_rejected_without_any_update():
    q, y, ids = data()
    for qq, yy, ii, seed in ((q.astype(np.float32), y, ids, 17), (q[:, :24], y, ids, 17),
                             (q, y + 19, ids, 17), (q, y, ids[:-1], 17),
                             (q, y, ids, True), (np.full_like(q, -128), y, ids, 17)):
        with pytest.raises(ValueError):
            initialize_training(qq, yy, ii, seed)
    for updates in (-1, 501, True):
        state = initialize_training(q, y, ids, 17)
        with pytest.raises(ValueError):
            advance_training(state, q, y, ids, updates)
        assert state["step"] == 0


def test_25dim_initial_checkpoint_exports_through_existing_C_kernel(tmp_path):
    from autorole.models.int8_mlp import quantize_mlp, write_c_header, accumulate_mlp
    q, y, ids = data()
    state = initialize_training(q, y, ids, 17)
    model = quantize_mlp(state["params"])
    assert model["dimension"] == 25 and model["hidden"] == 32 and model["n_classes"] == 19
    write_c_header(model, tmp_path / "model.h")
    binary = tmp_path / "infer"
    subprocess.run(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", str(tmp_path), "src/autorole/models/int8_mlp.c", "-o", str(binary)], check=True)
    incoming, outgoing = tmp_path / "input", tmp_path / "output"
    incoming.write_bytes(q.tobytes())
    subprocess.run([str(binary), str(incoming), str(outgoing)], check=True)
    actual = np.frombuffer(outgoing.read_bytes(), dtype="<i4").reshape(len(q), 19)
    assert np.array_equal(actual, accumulate_mlp(model, q))
    assert state["step"] == 0
