from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from autorole.models.gas_cost_domain import assess_cost_readiness,audit_cost_domain_source,validate_cost_domain

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('gas_readiness_cli',ROOT/'scripts/experiments/audit_gas_pilot_readiness.py')
CLI=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(CLI)


def domain():return yaml.safe_load((ROOT/'configs/tasks/gas_deployment_cost_domain_v1.yaml').read_text())


def test_real_domain_has_all_actual_code_anchors_and_separate_readiness():
    value=validate_cost_domain(domain());audit=audit_cost_domain_source(value,ROOT)
    assert len(value['components'])==len(audit['source_anchors'])==22
    assert audit['source_catalogue_available']is True and audit['missing_components']==[]
    assert audit['buffer_gap_audit']['auditable']is True
    assert set(audit['buffer_gap_audit']['initial_direct_nonempty_assignments'])=={'buffer_reads_writes_bytes','peak_live_buffers'}
    assert audit['observed_deployment_completion_handler']is False


def test_missing_rules_and_invented_symbol_prefix_are_rejected():
    bad=domain();bad['closure_rules']=[]
    with pytest.raises(ValueError):validate_cost_domain(bad)
    bad=domain();bad['components'][0]['symbol']='invented.prefix.'+bad['components'][0]['symbol']
    assert bad['components'][0]['id']in audit_cost_domain_source(bad,ROOT)['missing_components']


def test_actual_incomplete_report_cannot_be_relabelled_by_prospective_domain():
    path=ROOT/'outputs/p1r_spatial/gas_raw_payload_preflight_v1/report_seed0_mode3.json.gz'
    if not path.is_file():pytest.skip('retained generated evidence unavailable')
    report=json.loads(gzip.decompress(path.read_bytes()))['report'];value=domain();audit=audit_cost_domain_source(value,ROOT)
    outcome=assess_cost_readiness(value,[report],audit,{'terminal_result_verified':True,'transfer_complete':True,'complete_catalogue':True})
    assert outcome['all17cost_axes_complete']is False and outcome['scientific_pilot_ready']is False
    forged=deepcopy(report);forged['coverage']['complete']=True
    with pytest.raises(ValueError):assess_cost_readiness(value,[forged],audit,{'complete':True})


def test_cli_exit_status_does_not_upgrade_readiness(monkeypatch,tmp_path):
    result=dict(assessment=dict(scientific_pilot_ready=False,reports_validated=30,blockers=['incomplete evidence']),publication_ready=False)
    monkeypatch.setattr(CLI,'audit_readiness',lambda:deepcopy(result))
    target=tmp_path/'readiness.json';assert CLI.main(['--output',str(target)])==2
    assert json.loads(target.read_text())==result
    audit=tmp_path/'audit.json';assert CLI.main(['--audit-only','--output',str(audit)])==0
    assert json.loads(audit.read_text())==result
    assert CLI.main(['--audit-only','--output',str(target)])==1
