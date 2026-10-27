"""Fail closed before source/model use, while retaining failed solver evidence."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/data'))
pilot = importlib.import_module('run_casas_local_history')


@pytest.mark.parametrize('change', ['config', 'modules', 'source', 'stage'])
def test_incompatible_prior_rejected_before_artifact_decode(tmp_path, monkeypatch, change):
    cfg = {'source': {'fit_arrays': {'path': 'never_decode.npz', 'sha256': 'source'}}}
    config = tmp_path/'protocol.yaml'; config.write_text(yaml.safe_dump(cfg))
    module = tmp_path/'module.py'; module.write_text('frozen = True\n')
    folder = tmp_path/'encoder_CUR'; folder.mkdir()
    value = {'complete': True, 'stage': 'encoder_CUR', 'provenance': {
        'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
        'module_sha256': {'module.py': hashlib.sha256(module.read_bytes()).hexdigest()}},
        'input_bindings': [{'path': str(tmp_path/'never_decode.npz'), 'sha256': 'source'}],
        'artifacts': [{'path': str(tmp_path/'must_not_be_opened'), 'sha256': 'missing', 'size_bytes': 0}]}
    if change == 'config': value['provenance']['config_sha256'] = 'changed'
    if change == 'modules': value['provenance']['module_sha256'] = {}
    if change == 'source': value['input_bindings'][0]['sha256'] = 'changed'
    if change == 'stage': value['stage'] = 'receiver_CUR'
    (folder/'result.json').write_text(json.dumps(value))
    for key, val in [('ROOT', tmp_path), ('BASE', tmp_path), ('CONFIG', config), ('MODULES', ('module.py',))]: monkeypatch.setattr(pilot, key, val)
    with pytest.raises(ValueError, match='prior'):
        pilot.prior('encoder_CUR')


def test_rejected_fit_keeps_trace_and_certificate(tmp_path, monkeypatch):
    failed = {'success': False, 'gap_upper_bound': 2., 'status': 1, 'nit': 300, 'nfev': 400,
              'trace': [{'loss': 3., 'gradient_norm': .1}]}
    monkeypatch.setattr(pilot, 'fit_convex', lambda *a, **k: failed)
    cfg = {'optimizer': dict(basis='linear', n_classes=11, ridge=.001, maxiter=300, maxfun=500, gtol=1e-8, ftol=1e-14)}
    with pytest.raises(ValueError, match='certificate'):
        pilot.fit(None, None, cfg, tmp_path)
    assert json.loads((tmp_path/'model.json').read_text()) == failed
