from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from autorole.models.wear_joint_pool import (
    decode_hidden_packet, decode_score_packet, encode_hidden_packet, encode_score_packet,
    group_cases, pool_hidden, pool_scores, write_pool_header,
)


def _weights():
    return (np.arange(32 * 19, dtype=np.int16).reshape(32, 19) % 17 - 8).astype(np.int8), np.arange(19, dtype=np.int32) - 9


def test_score_pool_is_int64_valid_masked_and_first_tied():
    scores = np.zeros((2, 4, 19), dtype=np.int32)
    scores[0, :, 0] = np.iinfo(np.int32).max; scores[0, :, 1] = np.iinfo(np.int32).max
    scores[1, :, 3] = 0; scores[1, :, 4] = 0
    valid = np.array([[True, True, True, True], [False, False, False, False]])
    total, picked = pool_scores(scores, valid)
    assert total.dtype == np.int64 and total[0, 0] == 4 * np.iinfo(np.int32).max
    assert picked.tolist() == [0, 0] and np.array_equal(total[1], np.zeros(19, dtype=np.int64))


def test_hidden_pool_counts_bias_only_for_available_entries_and_rejects_bad_domains():
    w2, b2 = _weights(); hidden = np.zeros((1, 4, 32), dtype=np.int8); hidden[0, :, 0] = [1, 0, 3, 4]
    total, picked = pool_hidden(hidden, np.array([[True, False, True, True]]), w2, b2)
    assert np.array_equal(total[0], (8 * w2[0].astype(np.int64)) + 3 * b2.astype(np.int64))
    assert picked[0] == np.argmax(total[0])
    with pytest.raises(ValueError): pool_hidden(np.full((1, 4, 32), -1, dtype=np.int8), np.ones((1, 4), bool), w2, b2)
    with pytest.raises(ValueError): pool_scores(np.zeros((1, 4, 19), dtype=np.int64))


def test_age_and_marginal_cases_are_causal_reset_safe_and_ownonly_is_duplicate_ready():
    source = np.zeros((9, 4, 19), dtype=np.int32)
    source[:, :, 0] = np.arange(9)[:, None]; blocks = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)
    aligned, mixed, av, mv = group_cases(source, blocks)
    assert aligned.shape == (9, 4, 4, 19) and mixed.shape == aligned.shape
    assert not av[4, 1].any()
    np.testing.assert_array_equal(mv[4, 1], [False, False, False, True])
    assert av[8, 3].all() and aligned[8, 3, 2, 0] == 5
    assert mv[8, 1, 3] and mixed[8, 1, 3, 0] == 8  # (1 + 3) % 4 is current
    own = np.repeat(source[8:9, 2:3], 4, axis=1)
    own_total, _ = pool_scores(own); assert own_total[0, 0] == 4 * source[8, 2, 0]


def test_all_144_age_marginal_and_reset_slots_have_no_future_or_cross_block_donor():
    scores = np.zeros((9, 4, 19), dtype=np.int32)
    scores[:, :, 0] = np.arange(36, dtype=np.int32).reshape(9, 4)
    blocks = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=np.int16)
    aligned, mixed, av, mv = group_cases(scores, blocks)
    checked = 0
    for tick in range(9):
        run_start = 0 if tick < 4 else 4 if tick < 8 else 8
        for age in range(4):
            for node in range(4):
                donor = tick - age
                assert av[tick, age, node] == (donor >= run_start)
                assert aligned[tick, age, node, 0] == (scores[donor, node, 0] if donor >= run_start else 0)
                donor = tick - ((age + node) % 4)
                assert mv[tick, age, node] == (donor >= run_start)
                assert mixed[tick, age, node, 0] == (scores[donor, node, 0] if donor >= run_start else 0)
                checked += 1
    assert checked == 144


def test_codecs_round_trip_and_reject_noncanonical_or_out_of_domain_packets():
    scores = np.arange(19, dtype=np.int32); hidden = np.arange(32, dtype=np.int8)
    got, tick, valid = decode_score_packet(encode_score_packet(scores, 0xFFFFFFFF, True))
    assert np.array_equal(got, scores) and (tick, valid) == (0xFFFFFFFF, True)
    got, tick, valid = decode_hidden_packet(encode_hidden_packet(hidden, 9, True))
    assert np.array_equal(got, hidden) and (tick, valid) == (9, True)
    with pytest.raises(ValueError): encode_score_packet(scores, 1, False)
    with pytest.raises(ValueError): decode_hidden_packet(bytes([128]) + bytes(36))
    with pytest.raises(ValueError): decode_score_packet(bytes(80) + b"\x02")


def test_c_scalar_differential_construction_with_tiny_analytic_weights(tmp_path):
    compiler = shutil.which("cc"); assert compiler
    w2, b2 = np.zeros((32, 19), dtype=np.int8), np.arange(19, dtype=np.int32) - 9
    w2[0, :3] = [2, -3, 4]; w2[1, :3] = [-1, 5, 0]
    write_pool_header(w2, b2, tmp_path / "pool_model.h")
    source = Path(__file__).resolve().parents[1] / "src/autorole/models/wear_joint_pool.c"; binary = tmp_path / "pool"
    subprocess.run([compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path), str(source), "-o", str(binary)], check=True, timeout=10)
    hidden = np.zeros((4, 32), dtype=np.int8); hidden[:, :2] = [[1, 2], [0, 4], [3, 0], [0, 0]]; valid = np.array([1, 1, 1, 0], dtype=np.uint8)
    payload = b"".join(bytes((valid[i],)) + hidden[i].tobytes() for i in range(4))
    actual = subprocess.run([str(binary), "--hidden"], input=payload, stdout=subprocess.PIPE, check=True, timeout=10).stdout
    sums = np.asarray(struct.unpack("<19q", actual[:152]), dtype=np.int64); expected, picked = pool_hidden(hidden[None], valid[None].astype(bool), w2, b2)
    assert np.array_equal(sums, expected[0]) and actual[152] == picked[0]
    scores = np.zeros((4, 19), dtype=np.int32); scores[0, :3] = [11, -2, 5]; scores[1] = scores[0]; scores[3, :3] = [-3, 9, 1]
    score_valid = np.array([1, 1, 0, 1], dtype=np.uint8)  # duplicate own-only slots and zero startup
    payload = b"".join(bytes((score_valid[i],)) + scores[i].astype("<i4").tobytes() for i in range(4))
    actual = subprocess.run([str(binary), "--scores"], input=payload, stdout=subprocess.PIPE, check=True, timeout=10).stdout
    sums = np.asarray(struct.unpack("<19q", actual[:152]), dtype=np.int64); expected, picked = pool_scores(scores[None], score_valid[None].astype(bool))
    assert np.array_equal(sums, expected[0]) and actual[152] == picked[0]
