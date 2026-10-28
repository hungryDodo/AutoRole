"""Information, certificate, artifact, and gate fences for the lease probe."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/data'))
import casas_lease_io as io
import run_casas_paid_lease as runner
from autorole.models.soft_code import fit_soft
from autorole.utils.provenance import file_evidence


def test_held_evaluation_requires_certificate_before_source(monkeypatch, tmp_path):
    monkeypatch.setattr(io, 'pair', lambda *a: (2, 8))
    def reject(*a): raise ValueError('certificate missing')
    def forbidden(*a): raise AssertionError('source opened before certificate')
    monkeypatch.setattr(runner, 'model', reject)
    monkeypatch.setattr(io, 'load_source', forbidden)
    with pytest.raises(ValueError, match='certificate'):
        runner.evaluate({}, tmp_path, [], 0, 0, 'learned')
    with pytest.raises(ValueError, match='held policy roster'):
        runner.evaluate({}, tmp_path, [], 0, 5, 'learned')


def test_task_decoder_roster_excludes_every_held_day(monkeypatch, tmp_path):
    requests = []
    monkeypatch.setattr(io, 'pair', lambda *a: (2, 8))
    monkeypatch.setattr(io, 'prior', lambda name, bindings: requests.append(name))
    def rows(name, filename):
        day = int(name.split('_d')[1].split('_')[0])
        return {'features': np.full((1, 806), day), 'scene_ticks': np.array([day*8640]),
                'target_ids_private': np.array([day % 11])}
    monkeypatch.setattr(runner, 'read_npz', rows)
    def fit(x, targets, weights, **options):
        assert np.all((x[:, 0] >= 5) & (x[:, 0] <= 9))
        assert len(x) == 25 and targets.shape == (25, 11) and np.isfinite(weights).all()
        return {'success': True, 'gap_upper_bound': 0., 'cost': {}}
    monkeypatch.setattr(runner, 'fit_soft', fit)
    runner.fit_task({'task_decoder': {'optimizer': {}}}, tmp_path, [], 0)
    assert len(requests) == 25 and all('_d'+str(d)+'_' not in s for s in requests for d in range(5))


def test_full_fixed_class_decoder_accepts_missing_fold_classes():
    head = fit_soft(np.zeros((3, 806)), np.eye(11)[[0, 0, 0]], np.ones(3))
    assert head['success'] and head['gap_upper_bound'] <= 1e-6
    assert head['theta'].shape == (807, 11)


def test_prior_authentication_rejects_artifact_and_module_tampering(monkeypatch, tmp_path):
    monkeypatch.setattr(io, 'ROOT', tmp_path); monkeypatch.setattr(io, 'BASE', tmp_path)
    cfg = tmp_path/'config.yaml'; cfg.write_text('test')
    code = tmp_path/'code.py'; code.write_text('pass')
    monkeypatch.setattr(io, 'CONFIG', cfg); monkeypatch.setattr(io, 'MODULES', ('code.py',))
    monkeypatch.setattr(io, 'qualification', lambda *a: 'qualified')
    out = tmp_path/'stage'; out.mkdir(); artifact = out/'raw.bin'; artifact.write_bytes(b'original')
    report = {'complete': True, 'stage': 'stage', 'provenance': {'config_sha256': io.sha(cfg),
              'module_sha256': {'code.py': io.sha(code)}, 'instrument_qualification_sha256':'qualified'}, 'artifacts': [file_evidence(artifact)], 'input_bindings': []}
    (out/'result.json').write_text(json.dumps(report))
    assert io.prior('stage', [])['complete']
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError): io.prior('stage', [])
    artifact.write_bytes(b'original'); code.write_text('changed')
    with pytest.raises(ValueError, match='prior identity'): io.prior('stage', [])


def test_signed_negative_source_cannot_wrap_to_u16(monkeypatch, tmp_path):
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    path = tmp_path/'source'; path.write_bytes(b'mock source')
    on = np.zeros((86400, 31), np.int32); on[0, 0] = -1
    scored = np.arange(86400) < 350
    arrays = {'on_counts': on, 'off_counts': np.zeros_like(on), 'target_ids': np.zeros(86400, np.int16), 'scored_mask': scored}
    monkeypatch.setattr(io.source, 'interval', lambda p, key, tail: arrays[key])
    with pytest.raises(ValueError, match='source domain'):
        io.load_source({'source': {'path': 'source', 'sha256': io.sha(path)}}, [])


def test_effect_must_beat_each_matched_control(monkeypatch, tmp_path):
    accuracy = {'fixed_cyclic': .6, 'fixed_static': .8, 'alternating_leases': .65,
                'cyclic_without_control_ticks': .55, 'static_without_control_ticks': .75, 'learned': .7}
    cost = {k: 0 for k in ('TX_bytes', 'RX_bytes', 'control_TX_bytes', 'control_RX_bytes', 'slot_tests',
                         'B12_overflows', 'individual_recipient_B12_overflows', 'aggregate_RX_cap_overflows',
                         'utility_decision_calls','utility_prediction_MACs','utility_scaler_subtractions','utility_scaler_divisions','utility_bias_adds','utility_comparisons','logical_task_readout_MACs')}
    monkeypatch.setattr(io, 'prior', lambda *a: {'costs': cost,'analytical_host_state_bytes':147})
    def prediction(name, filename):
        policy = next(p for p in accuracy if name.endswith('_'+p))
        p = np.full((35, 11), (1-accuracy[policy])/10); p[:, 0] = accuracy[policy]
        return {'probabilities': p, 'target_ids_private': np.zeros(35, np.int64)}
    monkeypatch.setattr(runner, 'read_npz', prediction)
    result = runner.summarize({}, tmp_path, [])
    assert result['contrasts']['fixed_cyclic']['NLL_gain_nats_per_onset'] > 0
    assert result['contrasts']['fixed_static']['NLL_gain_nats_per_onset'] < 0
    assert not result['numerical_predictability_gate'] and result['primary_predictability_gate'] is None


def test_private_labels_and_evaluation_mask_do_not_change_actions(tmp_path, monkeypatch):
    on = np.zeros((8640, 31), np.uint16); off = on.copy()
    predictor = {'theta': np.zeros(807), 'mean': np.zeros(806), 'std': np.ones(806)}
    first, second = tmp_path/'first', tmp_path/'second'; first.mkdir(); second.mkdir()
    calls=[]
    real=io.choose_modes
    def predict_once(model, features):
        calls.append(features.copy())
        return real(model, features)
    monkeypatch.setattr(io, 'choose_modes', predict_once)
    a = np.arange(8640) % 1000 == 0; b = np.arange(8640) % 1000 == 1
    report=io.write_trace(first, runner.LeaseNetwork((2, 8)), on, off, np.zeros(8640, np.int64), a, 'learned', predictor)
    io.write_trace(second, runner.LeaseNetwork((2, 8)), on, off, np.full(8640, 10, np.int64), b, 'learned', predictor)
    assert (first/'trace_jobs.json.gz').read_bytes() == (second/'trace_jobs.json.gz').read_bytes()
    assert (first/'controls.json.gz').read_bytes() == (second/'controls.json.gz').read_bytes()
    assert len(calls)==576 and report['costs']['utility_decision_calls']==288
    assert report['costs']['utility_prediction_MACs']==806*288 and report['utility_model_scaler_bytes_float64']==19352
    with np.load(first/'boundary.npz') as x, np.load(second/'boundary.npz') as y:
        assert np.array_equal(x['features'], y['features']) and np.array_equal(x['modes'], y['modes'])


def test_stale_instrument_qualification_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(io, 'ROOT', tmp_path); monkeypatch.setattr(io, 'BASE', tmp_path)
    d=tmp_path/'synthetic_qualification_v1'; d.mkdir()
    instrument=tmp_path/'instrument.py'; instrument.write_text('new source')
    result={'complete':True,'cases':[{'all_sender_jobs_and_final_exact':True,'all_receiver_fields_and_806_exact':True}]*6,
            'source_sha256':{'instrument.py':'0'*64}}
    (d/'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='instrument changed'):
        io.qualification([])
