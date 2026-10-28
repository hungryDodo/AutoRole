"""Differential tests of the independent timestamp-set replay instrument."""
import sys
import json
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/data'))
import replay_casas_paid_lease as replay
from replay_casas_paid_lease import RefState
from replay_casas_paid_lease_learning import saved_ridge_residual
from autorole.data.casas_paid_lease import LeaseNetwork
from autorole.utils.provenance import file_evidence, verify_file_evidence


@pytest.mark.parametrize('offset', [43, 86400])
@pytest.mark.parametrize('policy', ['cyclic', 'static', 'mixed'])
def test_timestamp_sets_match_qualified_sender_and_wire_only_receiver(offset, policy):
    net = LeaseNetwork((2, 8), offset, paid=policy == 'mixed', mode=int(policy == 'static'))
    reference = RefState(offset, (2, 8))
    for t in range(67):
        nodes = np.arange(31)
        on = (((17*t+29*nodes) % 11 == 0)*65535).astype(np.uint16)
        off = (((13*t+7*nodes) % 13 == 0)*32).astype(np.uint16)
        mode = (t//30) % 2 if policy == 'mixed' else int(policy == 'static')
        if net.boundary:
            for key, value in reference.snapshot().items():
                np.testing.assert_array_equal(value, net.snapshot()[key])
        actual = net.step(on, off, **({'mode': mode} if net.boundary else {}))
        jobs, tx, scans = reference.step(on, off, mode, policy == 'mixed')
        assert jobs == actual['jobs'] and tx == actual['costs']['raw_TX_bytes']
        assert scans == actual['costs']['slot_tests'] and reference.last_costs == actual['costs']
        assert reference.last_control == actual['control']
        for key, value in actual['observation'].items():
            if key != 'observed_counts':
                expected = reference.snapshot()[key]
                assert value.dtype == expected.dtype
                np.testing.assert_array_equal(value, expected)
    assert reference.final_bytes() == net.sender.snapshot()['final_bytes']


def test_independent_branch_clone_preserves_anchor_and_reconstructs_all31():
    anchor = RefState(43, (2, 8))
    on = np.zeros(31, np.uint16); on[[2, 8, 30]] = 65535
    off = np.zeros(31, np.uint16)
    anchor.step(on, off, 0, True)
    before = anchor.final_bytes()
    fork = anchor.clone()
    fork.step(np.zeros(31, np.uint16), off, 0, True)
    assert anchor.t == 1 and anchor.final_bytes() == before
    assert fork.t == 2 and fork.final_bytes() != before


def test_saved_ridge_residual_catches_sub_tolerance_coefficient_perturbation():
    design = np.ones((100, 3)); y = np.zeros(100)
    assert saved_ridge_residual(design, y, np.zeros(3), 0.) == 0
    with pytest.raises(ValueError, match='saved utility normal residual'):
        saved_ridge_residual(design, y, np.full(3, 9e-10), 0.)


def test_summary_reauthenticates_models_and_rejects_substituted_proofs(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, 'ROOT', tmp_path); monkeypatch.setattr(replay, 'BASE', tmp_path)
    cfg = tmp_path/'cfg'; cfg.write_text('frozen')
    monkeypatch.setattr(replay.io, 'CONFIG', cfg); monkeypatch.setattr(replay.io, 'MODULES', ())
    model = tmp_path/'model.json'; model.write_text('frozen model'); edge = file_evidence(model)
    monkeypatch.setattr(replay.io, 'prior', lambda *a: verify_file_evidence(edge))
    name = 'replay_stream_f0_d5_fixed_cyclic'; out = tmp_path/name; out.mkdir()
    report = {'schema': 'autorole.casas.paid-lease-independent-replay.v1', 'stage': name, 'complete': True,
              'provenance': {'config_sha256': replay.sha(cfg), 'module_sha256': {}},
              'elapsed_seconds': .1, 'resources': {'address_space_limit_bytes': 1 << 30},
              'all_source_state_wire_receiver_calendar_costs_exact': True, 'input_bindings': [edge]}
    (out/'result.json').write_text(json.dumps(report))
    assert replay.replay_report(name, [])['complete']
    model.write_text('changed model')
    with pytest.raises(ValueError): replay.replay_report(name, [])
    model.write_text('frozen model'); report['stage'] = 'replay_stream_f1_d0_fixed_cyclic'
    (out/'result.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='runtime replay identity'): replay.replay_report(name, [])
