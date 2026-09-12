"""Frozen-weight restoration, prefix integrity and cost boundary checks."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'src'))
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('local_validation', ROOT / 'scripts/data/run_indoor_local_student_validation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_phase_projection_counts_rosters_only_once(monkeypatch):
    module = runner(monkeypatch)
    assert module.projected_seconds(2., {'selection': 5911, 'replication': 15563}, 105) == pytest.approx(
        1.25 * 2 * (5902 + 15548) / 104)
    with pytest.raises(ValueError):
        module.projected_seconds(2., {'selection': 5911}, 1)


def test_prefix_requires_all_arms_and_exact_shape_values(monkeypatch):
    module = runner(monkeypatch)
    parent = {'a': {'perstep_squared_errors': [[[1.]], [[2.]]]}}
    module.assert_prefix({'a': {'perstep_squared_errors': [[[1.]], [[2.]], [[3.]]]}}, parent, 2)
    for bad in ({}, {'a': {'perstep_squared_errors': [[[1.]]]}},
                {'a': {'perstep_squared_errors': [[[1.]], [[3.]]]}}):
        with pytest.raises(ValueError):
            module.assert_prefix(bad, parent, 2)


def test_frozen_restore_matches_predictions_and_rejects_nonfinite(monkeypatch):
    module = runner(monkeypatch)
    from autorole.data.local_set_decoder import LocalSetDecoder, snapshot_batch
    from autorole.data.local_receipt_history import LocalReceiptHistory
    original = LocalSetDecoder(2, 30, mode='direct', prediction_mode='hold_residual', zero_head=True)
    with torch.no_grad():
        original.head.bias.fill_(.25)
    name = 'direct_h30_peer_seed1'
    weights = {k: v.detach().tolist() for k, v in original.state_dict().items()}
    parent = {'config': {'models': [{'name': 'direct_h30_peer'}], 'model_seeds': [1]},
              'result': {'training': {'weights': {name: weights}}}}
    restored = module.restore_models(parent)[name]
    history = LocalReceiptHistory(2, 1)
    history.advance(0, [2., 3.])
    batch = snapshot_batch([history.advance(1)], 2)
    torch.testing.assert_close(original(batch)[0], restored(batch)[0], rtol=0, atol=0)
    parent['result']['training']['weights'][name]['head.bias'][0] = float('nan')
    with pytest.raises(ValueError, match='nonfinite'):
        module.restore_models(parent)


def test_readiness_never_opens_campaign(monkeypatch, capsys):
    module = runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('campaign opened'))
    assert module.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_cost_refusal_never_opens_campaign(monkeypatch, tmp_path):
    module = runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('campaign opened'))
    monkeypatch.setattr(module, '_inside_output', lambda _: tmp_path / 'refusal.json')
    monkeypatch.setattr(module, 'projected_seconds', lambda *_: 601.)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(key, '1')
    torch.set_num_threads(1)
    assert module.main(['--allow-source-check']) == 0
    import json
    result = json.loads((tmp_path / 'refusal.json').read_text())['result']
    assert result['status'] == 'SOURCEFREE_COST_EXCEEDED'
    assert not result['training_executed'] and not result['native_evaluation_executed']
