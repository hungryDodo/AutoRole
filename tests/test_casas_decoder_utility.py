"""Causal source alignment and exact frozen-decoder intervention checks."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts/data'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('utility_runner', SCRIPTS/'run_casas_decoder_utility.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_latest_source_is_public_last_query_including_initial_unknown():
    ticks = np.arange(100, dtype=np.uint32)
    source = runner.latest_sources(ticks)
    last = np.full(31, -1)
    for t in range(100):
        last[(2*t)%31] = t
        last[(2*t+1)%31] = t
        assert np.array_equal(np.where(source[t] < 0, -1, source[t]), last)
    assert np.all(source <= ticks[:, None])


def test_counterfactual_soft_targets_match_literal_decoder_with_clipping():
    rng = np.random.default_rng(7)
    cache = rng.integers(0, 11, size=(3, 31), dtype=np.uint8)
    features = runner.replace_codes(rng.uniform(size=(3, 806)), cache)
    model = {'mean': rng.uniform(-.5, .5, 806), 'std': rng.uniform(.01, .1, 806),
             'theta': rng.normal(size=(807, 11))*.2}
    scene = np.repeat(np.arange(3), 31)
    nodes = np.tile(np.arange(31), 3)
    y = np.array([1, 5, 9])
    actual = runner.teacher_targets(model, features, y, scene, nodes)
    logp = np.empty((len(scene), 11))
    for i, (s, n) in enumerate(zip(scene, nodes)):
        for code in range(11):
            moved = cache[s:s+1].copy()
            moved[0, n] = code
            changed = runner.replace_codes(features[s:s+1], moved)
            logp[i, code] = runner.log_probs(runner.decoder_logits(model, changed))[0, y[s]]
    expected = np.exp(logp-logp.max(1, keepdims=True))
    expected /= expected.sum(1, keepdims=True)
    assert np.allclose(actual, expected, atol=2e-14, rtol=2e-13)
    assert np.allclose(actual.sum(1), 1.)


def test_code_replacement_preserves_unknown_and_all_noncode_fields():
    rng = np.random.default_rng(10)
    features = rng.normal(size=(2, 806))
    cache = np.full((2, 31), 255, np.uint8)
    cache[1, 3] = 7
    changed = runner.replace_codes(features, cache).reshape(2, 31, 26)
    assert np.array_equal(changed[:, :, :10], features.reshape(2, 31, 26)[:, :, :10])
    assert np.all(changed[0, :, 10:] == 0)
    assert changed[1, 3, 17] == 1 and changed[1, :, 10:].sum() == 1


def test_int8_feature_reconstruction_matches_actual_integer_history_luts():
    from autorole.data.casas_context import encoder_features, compile_luts, lut_inputs
    from autorole.models.int8_linear import accumulate, quantize_head
    rng = np.random.default_rng(2)
    bounds = (31, 31, 30, 30, 1023, 1023)
    keys = ('current_on', 'current_off', 'age_on', 'age_off', 'rolling_on', 'rolling_off')
    history = {key: rng.integers(0, bound+6, (12, 31), dtype=np.uint32) for key, bound in zip(keys, bounds)}
    coords = np.array([[0, 0], [2, 30], [11, 14], [8, 2]])
    model = {'theta': rng.normal(size=(38, 11)), 'mean': rng.uniform(0, 1, 37),
             'std': rng.uniform(.01, 1, 37)}
    for use_history in (True, False):
        X = encoder_features(history, coords, use_history)
        expected = accumulate(quantize_head(model['theta'], n_classes=11),
                              lut_inputs(history, coords, compile_luts(model), use_history)).argmax(1)
        assert np.array_equal(runner.from_feature_int8(model, X), expected)


def test_private_interval_stops_before_numeric_later_fit_rows(tmp_path):
    import zipfile
    # A valid header, the permitted numeric prefix, and an invalid numeric tail.
    # A whole-member np.load would fail; this reader must materialize only FIT10.
    prefix = np.arange(86400, dtype='<i2')
    header = repr({'descr': '<i2', 'fortran_order': False, 'shape': (120960,)}).encode()+b'\n'
    payload = b'\x93NUMPY\x01\x00'+len(header).to_bytes(2, 'little')+header+prefix.tobytes()+b'closed tail'
    path = tmp_path/'private.npz'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('target_ids.npy', payload)
    assert np.array_equal(runner.interval(path, 'target_ids', ()), prefix)
