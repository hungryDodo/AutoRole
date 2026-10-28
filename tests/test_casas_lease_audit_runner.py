"""Pinned-parent and descriptive-decision guards for the audit runner."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/data'))
import audit_casas_paid_lease as audit
from autorole.utils.provenance import file_evidence


def test_parent_pin_and_bound_producer_report_checked_before_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, 'ROOT', tmp_path); monkeypatch.setattr(audit.parent, 'BASE', tmp_path)
    stage=tmp_path/'fit_task_f0'; stage.mkdir(); producer=stage/'result.json'; producer.write_text('original')
    proof=tmp_path/'parent.json'; proof.write_text(json.dumps({'complete':True,'all_required_proofs_complete':True,
                  'primary_predictability_gate':False,'input_bindings':[file_evidence(producer)]}))
    cfg={'parent':{'result':'parent.json','sha256':hashlib.sha256(proof.read_bytes()).hexdigest()}}
    inputs=audit.Inputs(cfg, [])
    def forbidden(*a): raise AssertionError('mutable producer manifest accepted')
    monkeypatch.setattr(audit.parent, 'prior', forbidden)
    producer.write_text('mutated')
    with pytest.raises(ValueError): inputs.report('fit_task_f0')
    with pytest.raises(ValueError,match='absent'): inputs.report('unbound')
    cfg['parent']['sha256']='0'*64
    with pytest.raises(ValueError,match='parent final proof identity'): audit.Inputs(cfg, [])


@pytest.mark.parametrize('patterns,changes,lacks,reject', [([False,False],[0,0],True,True),([False,True],[0,1],False,False),([True,True],[3,0],False,False)])
def test_falsifiers_preserve_direction_and_bothfold_scope(monkeypatch, tmp_path, patterns, changes, lacks, reject):
    rows=[]
    for fold in (0,1):
        rows.append({'fold':fold,'readout':{'relative_cyclic_optimism_pattern':patterns[fold]},'forecast':{},
                     'anchor':{'disagreement_count':changes[fold]},'state_support':{},'branch_NLL_nats_per_onset':{},
                     'readout_rows':[{'test':'readout'}],'class_rows':[{'test':'class'}]})
    monkeypatch.setattr(audit, 'prior', lambda name, bindings: rows[int(name[-1])])
    result=audit.summarize({}, tmp_path, [])
    assert result['relative_cyclic_optimism_lacks_support_on_both_folds'] is lacks
    assert result['anchor_action_sensitivity_rejected'] is reject
    assert result['parent616_gate_unchanged_false'] is True


def test_duplicate_fold_cannot_satisfy_twofold_falsifier(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, 'prior', lambda *a: {'fold':0})
    with pytest.raises(ValueError,match='both distinct'):
        audit.summarize({}, tmp_path, [])


def test_prior_rejects_swapped_fold_before_artifact_decode(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, 'BASE', tmp_path)
    d=tmp_path/'fold1';d.mkdir()
    (d/'result.json').write_text(json.dumps({'complete':True,'schema':'autorole.casas.lease-audit-result.v1','stage':'fold1','fold':0}))
    with pytest.raises(ValueError,match='audit fold identity'):
        audit.prior('fold1', [])
