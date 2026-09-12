import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('local_control_runner', ROOT / 'scripts/data/run_indoor_local_control.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_does_not_open_native_source(monkeypatch, capsys):
    m = runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('native opened'))
    assert m.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_risk_fit_excludes_calibration_labels_and_future_features(monkeypatch):
    m = runner(monkeypatch)
    from autorole.sim.causal_mesh import CausalMeshSimulator
    cfg, pc, _, _ = m.load_config()
    x = np.random.default_rng(42).normal(size=(105, 13, 2))
    changed = x.copy(); changed[53:] += 20
    mesh = CausalMeshSimulator(node_count=13, topology='ring')
    a, _, meta = m.train_risk(x, mesh, pc, cfg, 53)
    b, _, other = m.train_risk(changed, mesh, pc, cfg, 53)
    for key in ('weights', 'mean', 'scale'):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    assert meta['fit_rows'] == meta['calibration_rows'] == 52 * 26
    assert meta['calibration_targets'] != other['calibration_targets']
    assert m.projected_seconds(1., 2., cfg) == pytest.approx(1.25 * (3459 + 4 * 859) / 105)


def test_cost_refusal_retains_artifact_without_native_access(monkeypatch, tmp_path):
    m = runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('native opened'))
    monkeypatch.setattr(m, '_inside_output', lambda _: tmp_path / 'refusal.json')
    monkeypatch.setattr(m, 'projected_seconds', lambda *_: 601.)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(name, '1')
    assert m.main(['--allow-source-check']) == 0
    data = json.loads((tmp_path / 'refusal.json').read_text())
    assert data['result']['status'] == 'SOURCEFREE_COST_EXCEEDED'
    assert not data['result']['rosters']


def test_saved_audit_distinguishes_receive_count_from_unsensed_information(monkeypatch):
    m = runner(monkeypatch)
    actions = np.zeros((27, 2), bool); actions[0] = True; actions[1::4] = True
    data = {'sensing_actions': actions.tolist(), 'costs': {'receive_count': 14}, 'variants': {}}
    result = {'geometry': {'undirected_edges': [[0, 1]]},
              'rosters': {'r': {'p': {'arms': {'synchronous': data}}}}}
    audit = m.audit_saved_result(result)[0]
    assert audit['receipts_to_unsensed'] == 0 and audit['receipts_to_sensed'] == 14
    data['costs']['receive_count'] = 13
    with pytest.raises(ValueError):
        m.audit_saved_result(result)
