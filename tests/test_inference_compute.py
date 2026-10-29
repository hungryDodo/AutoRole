import copy
import numpy as np
import pytest
from autorole.data import inference_compute as core


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(core, 'SHAPE', (32000, 3))
    monkeypatch.setattr(core.dipco_signal, 'SECONDS', 2)
    monkeypatch.setattr(core.dipco_signal, 'SAMPLES', 32000)


def test_exact_generator_prefix_and_model_layout(small):
    q = core.synthetic_pcm('lcg_pcm')
    assert q.dtype == np.int16 and q.shape == (32000, 3)
    assert q.ravel()[:20].tolist() == [(1664525 * i + 1013904223) % 65536 - 32768 for i in range(20)]
    assert not core.synthetic_pcm('zero_pcm').any()
    for profile, macs, headbytes in [('band_linear', 96, 108), ('cheap_rbf', 570, 582)]:
        p = core.parameters(profile); m = p['model']
        assert m['W'].size == macs and m['W'].nbytes + m['bias'].nbytes == headbytes


@pytest.mark.parametrize('profile', core.PROFILES)
def test_complete_synthetic_pipeline_integer_dot_and_shapes(small, profile):
    fixture = core.prepare(profile, 'lcg_pcm')
    r = core.run_once(fixture, profile)
    assert r['features'].shape == (6, 32 if profile == 'band_linear' else 2)
    m = fixture['model']; expected = r['qinputs'].astype(np.int64) @ m['W'].astype(np.int64) + m['bias']
    np.testing.assert_array_equal(expected, r['accumulators'])
    np.testing.assert_array_equal(expected.argmax(1), r['predictions'])
    assert r['qinputs'].dtype == np.int8 and r['accumulators'].dtype == np.int32


def test_phase_clocks_and_summary_use_exact_raw_pairs(small, monkeypatch):
    counter = iter([(10, 20), (110, 220), (210, 420), (310, 620), (410, 820)])
    monkeypatch.setattr(core, 'stamp', lambda: next(counter))
    arrays, t = core.run_once(core.prepare('cheap_rbf', 'zero_pcm'), 'cheap_rbf', timed=True)
    np.testing.assert_array_equal(t, np.tile([100, 200], (4, 1)))
    r = {'timings_ns': np.tile(t, (9, 1, 1)), 'empty_counter_probes_ns': np.ones((64, 2), int)}
    s = core.summary(r)
    assert s['total_cpu']['median'] == 400 and s['median_head_CPU_share'] == .25
    assert s['median_head_CPU_share_sensitivity_lower'] == pytest.approx(98 / 400)
    assert s['median_head_CPU_share_sensitivity_upper'] == pytest.approx(100 / 392)
    assert not s['overhead_dominates_any_repetition']
    r['timings_ns'][0, 1, 0] = 0
    with pytest.raises(ValueError): core.summary(r)


def results_with_shares(band=.25, cheap=.05):
    return {r: {p: {w: {'median_head_CPU_share': v, 'median_head_CPU_share_sensitivity_lower': v - .01,
                        'median_head_CPU_share_sensitivity_upper': v + .01, 'overhead_dominates_any_repetition': False}
                   for w in core.WORKLOADS} for p, v in [('band_linear', band), ('cheap_rbf', cheap)]}
            for r in ('primary', 'repeat')}


def test_gate_requires_all_fixed_workloads_and_both_processes():
    r = results_with_shares(); assert core.summarize_gate(r)['decision'] == 'host_opportunity'
    r['repeat']['band_linear']['lcg_pcm'] = copy.deepcopy(r['repeat']['cheap_rbf']['lcg_pcm'])
    assert core.summarize_gate(r)['decision'] == 'no_host_opportunity'
    del r['repeat']['cheap_rbf']['zero_pcm']
    with pytest.raises(ValueError): core.summarize_gate(r)


def test_overhead_sensitive_crossing_remains_inconclusive():
    r = results_with_shares(band=.205)
    assert core.summarize_gate(r)['decision'] == 'inconclusive'
    r = results_with_shares(band=.195)
    assert core.summarize_gate(r)['decision'] == 'inconclusive'
    r = results_with_shares(); r['primary']['band_linear']['zero_pcm']['overhead_dominates_any_repetition'] = True
    assert core.summarize_gate(r)['decision'] == 'inconclusive'


@pytest.mark.parametrize('profile', core.PROFILES)
@pytest.mark.parametrize('workload', core.WORKLOADS)
def test_independent_windowwise_replay_and_clock_summaries(small, profile, workload):
    import importlib.util
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('cost_replay', root / 'scripts/data/replay_inference_compute.py')
    proof = importlib.util.module_from_spec(spec); spec.loader.exec_module(proof)
    x = core.prepare(profile, workload); actual = core.run_once(x, profile)
    expected = proof.outputs(profile, workload, windows=2)
    for key, value in actual.items():
        if key in ('features', 'basis'): np.testing.assert_allclose(value, expected[key], atol=1e-12, rtol=1e-12)
        else: np.testing.assert_array_equal(value, expected[key])
    import hashlib
    assert proof.pcm_sha(workload, total=x['pcm'].size) == hashlib.sha256(x['pcm'].tobytes()).hexdigest()
    t = np.tile(np.array([[1000, 2000], [2000, 3000], [3000, 4000], [4000, 5000]]), (9, 1, 1))
    probes = np.full((64, 2), 10)
    s = core.summary({'timings_ns': t, 'empty_counter_probes_ns': probes})
    assert proof.difference(proof.timing_summary(t, probes), s) == 0
