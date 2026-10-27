from __future__ import annotations

import numpy as np
import pytest

from autorole.data.casas_context import (coarse_context, compile_luts, decode_context,
    encoder_features, encode_context, lut_inputs, receiver_features, simulate_context,
    write_frontend_header)
from autorole.data.casas_wire import build_history
from autorole.models.int8_linear import quantize_input


def _data(ticks=3):
    on = np.zeros((ticks, 31), np.uint16); off = on.copy()
    mask = np.zeros_like(on, bool)
    for tick in range(ticks): mask[tick, [(2 * tick) % 31, (2 * tick + 1) % 31]] = True
    codes = np.full_like(on, 255); codes[mask] = 0
    return on, off, codes, mask


def test_encoder_is_causal_and_history_cut_precedes_normalization():
    on, off, _, _ = _data(); on[0, 0] = 7; h = build_history(on, off)
    coords = np.array([[0, 0], [1, 0]])
    full = encoder_features(h, coords, True); cut = encoder_features(h, coords, False)
    assert full.shape == (2, 37) and full[1, 2] == 1 / 30
    assert np.all(cut[:, 2:6] == 0) and np.array_equal(full[:, :2], cut[:, :2])
    poisoned = on.copy(); poisoned[2, 0] = 65535
    assert np.array_equal(full, encoder_features(build_history(poisoned, off), coords, True))


def test_luts_match_float_normalize_clip_and_quantize_exactly():
    on, off, _, _ = _data(); on[0, 0] = 31; off[1, 1] = 9; h = build_history(on, off)
    coords = np.array([[0, 0], [1, 1]])
    model = {"mean": np.linspace(-.2, .3, 37), "std": np.linspace(.2, 1.2, 37)}
    luts = compile_luts(model); q = lut_inputs(h, coords, luts)
    x = encoder_features(h, coords); expected = quantize_input(np.clip((x-model["mean"])/model["std"], -6, 6)/6, scale=1/127)
    assert np.array_equal(q, expected)


def test_context_codec_normal_escape_full_range_and_coarse_edges():
    assert len(encode_context(0, 1, 7, 7, 15)) == 6
    assert decode_context(encode_context(30, 2**32-1, 65535, 8, 0)) == (30, 2**32-1, 65535, 8, 0)
    assert [coarse_context(x, 30) for x in (0, 1, 5, 6, 29, 30)] == [12, 13, 13, 14, 14, 15]
    corrupt = bytearray(encode_context(0, 0, 7, 7, 0)); corrupt[4] |= 0x20
    with pytest.raises(ValueError): decode_context(corrupt)


def test_sparse_bootstrap_prior_is_learned_only_when_selected():
    on, off, codes, mask = _data(); poll = simulate_context(on, off, codes, mask, reporting="poll")
    sparse = simulate_context(on, off, codes, mask, reporting="sparse")
    assert poll["reportmask"].sum() == mask.sum() and not sparse["reportmask"].any()
    assert sparse["current_known"][0, 0] and sparse["context_cache"][0, 0] == 0
    assert sparse["context_cache"][0, 2] == 255 and sparse["context_source_age"][0, 2] == 30
    row = receiver_features(sparse, [0])[0].reshape(31, 26)
    assert row[0, 2] == 1 and row[0, 10] == 1 and not row[2, 10:].any()


def test_sparse_bootstrap_nonzero_context_sends_and_source_age_stales():
    on, off, codes, mask = _data(); codes[0, 0] = 3
    result = simulate_context(on, off, codes, mask, reporting="sparse")
    assert result["reportmask"][0, 0] and result["context_cache"][0, 0] == 3
    assert result["context_source_age"][1, 0] == 1 and result["context_source_age"][2, 0] == 2
    poll = simulate_context(on, off, codes, mask, reporting="poll")
    assert np.array_equal(result["context_cache"], poll["context_cache"])
    assert np.array_equal(receiver_features(result), receiver_features(poll))


def test_context_change_or_count_causes_sparse_send_and_id_order_is_preserved():
    on, off, codes, mask = _data(); codes[1, mask[1]] = 3; on[2, 4] = 1
    result = simulate_context(on, off, codes, mask, tick_offset=9, reporting="sparse")
    assert np.all(np.diff(result["offsets"]) > 0) and np.all(result["coords"][:, 0] >= 1)
    for start, end, (tick, node) in zip(result["offsets"], result["offsets"][1:], result["coords"]):
        assert decode_context(result["streams"][start:end])[:2] == (node, tick + 9)


def test_poll_and_sparse_caches_match_when_every_selected_cell_is_observed():
    on, off, codes, mask = _data()
    on[mask] = 1
    assert np.array_equal(simulate_context(on, off, codes, mask, reporting="poll")["context_cache"], simulate_context(on, off, codes, mask, reporting="sparse")["context_cache"])


def test_receiver_history_positions_and_frontend_header(tmp_path):
    on, off, codes, mask = _data(); result = simulate_context(on, off, codes, mask)
    result.update(history_age_on=np.full_like(on, 30), history_age_off=np.zeros_like(on),
                  history_rolling_on=np.full_like(on, 1023), history_rolling_off=np.zeros_like(on),
                  history_known_fraction=np.ones_like(on, float), history_source_age=np.full_like(on, 30))
    row = receiver_features(result, [0])[0].reshape(31, 26)[0]
    assert row[3:10].tolist() == [1, 0, 1, 0, 1, 1, 0]
    luts = compile_luts({"mean": np.zeros(37), "std": np.ones(37)})
    path = tmp_path / "frontend.h"; write_frontend_header(luts, path, True, 9)
    text = path.read_text(); assert "FRONTEND_USE_HISTORY 1" in text and "SOURCE_TICK_OFFSET 9u" in text and "INPUT_LUTS[37]" in text
    with pytest.raises(FileExistsError): write_frontend_header(luts, path, True, 9)


def test_receiver_full_range_h30_sum_is_accepted_and_clipped():
    on, off, codes, mask = _data(); result = simulate_context(on, off, codes, mask)
    result["history_rolling_on"] = np.full_like(on, 30 * 65535, dtype=np.uint32)
    result["history_rolling_off"] = np.full_like(on, 30 * 65535, dtype=np.uint32)
    row = receiver_features(result, [0])[0].reshape(31, 26)
    assert np.all(row[:, 5] == 1) and np.all(row[:, 6] == 1)


def test_invalid_unselected_code_and_non_k2_mask_rejected():
    on, off, codes, mask = _data(); codes[0, 5] = 0
    with pytest.raises(ValueError): simulate_context(on, off, codes, mask)
    codes[0, 5] = 255; mask[0, 2] = True
    with pytest.raises(ValueError): simulate_context(on, off, codes, mask)
