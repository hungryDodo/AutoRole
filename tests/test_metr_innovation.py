import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from autorole.data import metr_budget
from autorole.data import metr_innovation as audit


def test_npz_fit_allowlist_never_decodes_other_members(monkeypatch):
    accessed = []
    class Archive:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __getitem__(self, name):
            accessed.append(name)
            if name == 'fit_q': return np.zeros((8064, 207), np.int8)
            if name == 'fit_valid': return np.zeros((8064, 207), bool)
            raise AssertionError('forbidden NPZ value member')
    monkeypatch.setattr(audit.np, 'load', lambda path, allow_pickle: Archive())
    q, v = audit.load_fit('synthetic_only.npz')
    assert accessed == ['fit_q', 'fit_valid'] and not q.any() and not v.any()


def test_preacquisition_reference_strict_arrival_and_invalid_overwrite():
    q = np.array([[4, 10], [5, 15], [6, 0], [7, 20]], np.int8)
    v = np.ones_like(q, bool); v[2, 1] = False
    a = np.ones_like(v); peers = np.array([1, 0])
    ctx = metr_budget.build_context(q, v, 0)
    level, delta, packet, ref, arrival = audit.causal_remote(q, v, a, peers, ctx)
    assert arrival[0, 0] == -1 and not packet[0, 0] and not ref[1, 0]
    assert level[2, 0] == 15 and delta[2, 0] == 5 and ref[2, 0]
    assert arrival[3, 0] == 2 and not packet[3, 0]  # Latest invalid is not skipped.
    assert ctx['last_q'][3, 1] == 20  # Current q20 is unavailable remotely until tick4.


def test_inactive_value_and_validity_poison_cannot_change_remote_or_context():
    q = np.full((40, 2), 11, np.int8); v = np.ones_like(q, bool)
    active = metr_budget.activity(40, 2, 0, np.array([0, 1]))
    poison = q.copy(); poison[~active] = 127
    pv = v.copy(); pv[~active] = False
    peers = np.array([1, 0]); outputs = []
    for truth, valid in ((q, v), (poison, pv)):
        oq, ov = metr_budget.observe(truth, valid, active)
        context = metr_budget.build_context(oq, ov, 0)
        remote = audit.causal_remote(oq, ov, active, peers, context)
        outputs.append((context, remote))
    for name in ('last_q', 'last_valid', 'last_tick', 'ema'):
        np.testing.assert_array_equal(outputs[0][0][name], outputs[1][0][name])
    for before, after in zip(outputs[0][1], outputs[1][1]):
        np.testing.assert_array_equal(before, after)


def test_persistent_reference_continues_across_internal_fit_block_boundary():
    q = np.zeros((4035, 2), np.int8); v = np.zeros_like(q, bool)
    q[4030, 1] = 9; q[4032, 1] = 13; v[4030, 1] = v[4032, 1] = True
    a = np.zeros_like(v); a[4030, 1] = a[4032, 1] = True
    context = metr_budget.build_context(q, v, 0)
    level, delta, packet, ref, arrival = audit.causal_remote(q, v, a, np.array([1, 0]), context)
    assert arrival[4033, 0] == 4032 and packet[4033, 0] and ref[4033, 0]
    assert level[4033, 0] == 13 and delta[4033, 0] == 4


def test_streamed_moments_and_partial_projection_equal_explicit_residuals():
    rng = np.random.default_rng(628)
    x = np.zeros((1200, 87)); x[:, :4] = rng.normal(size=(1200, 4))
    noise = rng.normal(size=(1200, 3)); x[:, 84:] = x[:, :3] @ np.ones((3, 3)) * 3 + noise
    x[:, 86] += .4 * noise[:, 0]
    n, s, c = 0, np.zeros(87), np.zeros((87, 87))
    for chunk in np.array_split(x, 11): n, s, c = audit.moment_update(n, s, c, chunk)
    np.testing.assert_allclose(c, x.T @ x, atol=1e-9)
    stats = audit.block_statistics(n, s, c)
    z = np.column_stack((np.ones(n), x[:, :84]))
    residuals = x[:, 84:] - z @ np.linalg.lstsq(z, x[:, 84:], rcond=1e-10)[0]
    covariance = residuals.T @ residuals / n
    np.testing.assert_allclose(stats['partial_covariance'], covariance, atol=1e-11)
    expected = np.corrcoef(residuals.T)
    assert stats['partial_rho_level'] == pytest.approx(expected[0, 1], abs=1e-10)
    assert stats['partial_rho_innovation'] == pytest.approx(expected[0, 2], abs=1e-10)


def test_constant_singular_covariance_reports_null_not_zero():
    x = np.ones((100, 87)); n, s, c = audit.moment_update(0, np.zeros(87), np.zeros((87, 87)), x)
    stats = audit.block_statistics(n, s, c)
    assert stats['partial_rho_level'] is None and not stats['gate']
    assert 'degenerate_residual_variance' in stats['failure_reasons']
    assert audit.block_statistics(0, np.zeros(87), np.zeros((87, 87)))['count'] == 0


def test_global_gate_requires_all_six_passes_and_common_sign():
    blocks = [{'gate': True, 'partial_rho_innovation': .2} for _ in range(6)]
    assert audit.aggregate_gate(blocks) == (True, True)
    blocks[1]['partial_rho_innovation'] = -.2  # Within one case.
    assert audit.aggregate_gate(blocks) == (False, False)
    blocks[0]['partial_rho_innovation'] = -.2  # Across otherwise internally consistent cases.
    assert audit.aggregate_gate(blocks) == (False, False)
    for b in blocks: b['partial_rho_innovation'] = -.2
    assert audit.aggregate_gate(blocks) == (True, True)
    blocks[-1]['gate'] = False
    assert audit.aggregate_gate(blocks) == (False, True)
    with pytest.raises(ValueError): audit.aggregate_gate(blocks[:-1])


@pytest.mark.parametrize('matrix', [np.array([[2e-12, 1e-10, 0], [1e-10, 2e-12, 0], [0, 0, 1.]]),
                                    np.array([[1., .9, .9], [.9, 1., -.9], [.9, -.9, 1.]])])
def test_impossible_residual_covariance_is_instrument_failure(matrix):
    with pytest.raises(ValueError): audit.validate_residual(matrix)


def test_per_variable_variance_floor_and_frozen_gate():
    cov = np.zeros((87, 87)); cov[84:, 84:] = np.array([[1., .03, .12], [.03, 1., 0], [.12, 0, 1.]]) * 1e-7
    stats = audit.block_statistics(20000, np.zeros(87), cov * 20000)
    assert stats['partial_rho_innovation'] == pytest.approx(.12) and stats['gate']
    cov[84, 86] = cov[86, 84] = .09e-7
    assert not audit.block_statistics(20000, np.zeros(87), cov * 20000)['gate']


def test_offset_decomposition_and_all_edges_include_empty_rows():
    offset = audit.offset_statistics(np.array([2, 2]), np.array([2, 10]), np.array([4, 52]))
    assert offset['total_variance_qcodes2'] == 5 and offset['between_fraction'] == .8
    moments = {'edge_counts': np.zeros((2, 2), int), 'edge_sums': np.zeros((2, 2, 3)),
               'edge_cross': np.zeros((2, 2, 3, 3))}
    rows = audit.edge_rows(moments, ['a', 'b'], np.array([1, 0]), 'full')
    assert len(rows) == 4 and rows[3]['count'] == 0 and rows[0]['rho_change_level'] is None


def test_independent_tick_state_and_conditional_statistics(monkeypatch):
    root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('innovation_replay', root / 'scripts/data/replay_metr_innovation.py')
    proof = importlib.util.module_from_spec(spec); spec.loader.exec_module(proof)
    monkeypatch.setattr(proof, 'T', 40); monkeypatch.setattr(proof, 'N', 2)
    q = (np.arange(80).reshape(40, 2) % 30).astype(np.int8); valid = np.ones_like(q, bool)
    q[4, 1] = 0; valid[4, 1] = False
    active = metr_budget.activity(40, 2, 0, np.array([0, 1])); peers = np.array([1, 0])
    obs, mask = metr_budget.observe(q, valid, active); ctx = metr_budget.build_context(obs, mask, 0)
    em, last, stamp, ref, ref_valid, arrivals = proof.state_and_arrivals(obs, mask, active, peers)
    for actual, expected in ((em, ctx['ema']), (last, ctx['last_q']), (stamp, ctx['last_tick'])):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(arrivals, audit.causal_remote(obs, mask, active, peers, ctx)[4])
    covariance = np.zeros((87, 87)); covariance[84:, 84:] = [[1, .1, .3], [.1, 1, .1], [.3, .1, 1]]
    primary = audit.block_statistics(20000, np.zeros(87), covariance * 20000)
    independent = proof.partial(20000, np.zeros(87), covariance * 20000)
    for key in independent: assert independent[key] == primary[key]


def test_independent_raw_reader_binds_exact_fit_prefix(monkeypatch, tmp_path):
    import h5py
    root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('innovation_prefix', root / 'scripts/data/replay_metr_innovation.py')
    proof = importlib.util.module_from_spec(spec); spec.loader.exec_module(proof)
    monkeypatch.setattr(proof, 'T', 4); monkeypatch.setattr(proof, 'N', 2)
    monkeypatch.setattr(proof, 'digest', lambda path: proof.SOURCE_SHA)
    monkeypatch.setattr(proof, 'inspect_metadata', lambda path, ids: {
        'rows': 34272, 'stations': 2, 'expected_to_hdf_permutation': [0, 1],
        'datasets': {'block0_values': {'chunks': None, 'filters': [], 'dtype': '<f8'}}})
    class Dataset:
        id = None
        def __init__(self): self.id = self
        def get_offset(self): return 16
    class File:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __getitem__(self, name):
            assert name == 'df/block0_values'
            return Dataset()
    monkeypatch.setattr(h5py, 'File', lambda *args: File())
    fit = np.array([[0., 1.5], [2., float('nan')], [3.5, 4.], [-1., 500.]], dtype='<f8')
    source = tmp_path / 'synthetic.raw'
    source.write_bytes(bytes(16) + fit.tobytes() + np.full((10, 2), 12345., dtype='<f8').tobytes())
    calls = []; original = np.fromfile
    def bounded(stream, dtype, count):
        calls.append((stream.tell(), count))
        return original(stream, dtype=dtype, count=count)
    monkeypatch.setattr(proof.np, 'fromfile', bounded)
    q, valid = proof.raw_fit(source, ['a', 'b'], tmp_path / 'exposure.json')
    assert calls == [(16, 8)] and q.tolist() == [[0, 2], [2, 0], [4, 4], [0, 127]]
    assert valid.tolist() == [[False, True], [True, False], [True, True], [True, True]]


def test_independent_checks_every_edge_csv_and_offset_then_rejects_tamper(monkeypatch, tmp_path):
    import csv
    root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('innovation_csv', root / 'scripts/data/replay_metr_innovation.py')
    proof = importlib.util.module_from_spec(spec); spec.loader.exec_module(proof)
    monkeypatch.setattr(proof, 'N', 2)
    raw = np.array([[1, 2, 3], [3, 4, 5]], dtype=np.int64)
    moments = {'edge_counts': np.full((2, 2), 2), 'edge_sums': np.broadcast_to(raw.sum(0), (2, 2, 3)),
               'edge_cross': np.broadcast_to(raw.T @ raw, (2, 2, 3, 3)),
               'sender_counts': np.full((2, 2), 2), 'sender_sums': np.array([[2, 10], [2, 10]]),
               'sender_squares': np.array([[4, 52], [4, 52]]), 'attrition': np.ones((2, 5), int)}
    primary = {'blocks': [{'offset': audit.offset_statistics(moments['sender_counts'][b], moments['sender_sums'][b], moments['sender_squares'][b]),
                           'attrition': [1] * 5} for b in range(2)]}
    rows = audit.edge_rows(moments, ['a', 'b'], np.array([1, 0]), 'full')
    path = tmp_path / 'edges.csv'
    def write():
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    write()
    assert proof.descriptive_checks(moments, primary, path, ['a', 'b'], np.array([1, 0]), 'full')['edge_rows'] == 4
    rows[-1]['innovation_mean_qcodes'] += .01; write()
    with pytest.raises(AssertionError): proof.descriptive_checks(moments, primary, path, ['a', 'b'], np.array([1, 0]), 'full')
    # Empty and constant sender cohorts are legitimate null outcomes, not crashes.
    for total_n in (0, 2):
        moments['sender_counts'][:] = total_n; moments['sender_sums'][:] = total_n * 3
        moments['sender_squares'][:] = total_n * 9
        for b in range(2):
            primary['blocks'][b]['offset'] = audit.offset_statistics(moments['sender_counts'][b], moments['sender_sums'][b], moments['sender_squares'][b])
        rows[-1]['innovation_mean_qcodes'] -= .01; write()
        assert proof.descriptive_checks(moments, primary, path, ['a', 'b'], np.array([1, 0]), 'full')['all_edge_rows_and_offset_statistics']
        rows[-1]['innovation_mean_qcodes'] += .01
    empty = proof.partial(0, np.zeros(87), np.zeros((87, 87)))
    assert empty['partial_covariance'] is None and not empty['gate']
