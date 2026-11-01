"""Full declared logical cut only after authenticated source-owner coverage."""
from copy import deepcopy
import hashlib
import json
from .gas_owner_reference import load_owner_reference
from .gas_owner_source_validation import validate_owner_sources
from .gas_joined_domain_costs import derive_joined_domain_report
from .gas_caller_validation import _same


def derive_source_owned_cost_report(packet,*,seed,index,original_rows):
    if type(packet)is not dict or set(packet)!={'core','owner_sources','reference'}:raise ValueError('source-owned packet schema differs')
    reference,legacy,proof=load_owner_reference(seed,index)
    if not _same(packet['reference'],proof['data']):raise ValueError('source-owned packet reference hash differs')
    rows=tuple(original_rows)
    report=derive_joined_domain_report(packet['core'],legacy,original_rows=iter(rows))
    coverage=validate_owner_sources(packet['core'],packet['owner_sources'],legacy,reference_core=reference,original_rows=iter(rows))
    if not coverage['complete_named_owner_coverage']:raise ValueError('source owner coverage remains incomplete')
    axis=report['axes']['peak_live_buffers']
    if axis['value']!=coverage['peak']['deployment_with_workspace']:raise ValueError('source-owned peak differs from owner union')
    axis.update(complete=True,missing_components=[],source_fields=axis['source_fields']+['authenticated740/744 source-owner bijection, exact producer aliases, permitted last use and external row recipe'])
    report['schema']='autorole.gas-source-owned-cost-report.v3'
    report['coverage'].update(complete=all(a['complete']for a in report['axes'].values()),
        completed_axes=sum(a['complete']for a in report['axes'].values()),missing_components=[],
        scope='authenticated generated width92 qualification units only; complete declared named logical convention; not physical RAM/energy/latency or native admission')
    if report['coverage']['completed_axes']!=17 or not report['coverage']['complete']:raise ValueError('remaining declared logical cost obligation')
    report['owner_coverage']=coverage;report['reference_authentication']=proof
    for component in report['components']:
        included=component['id']not in{'offline_evaluator','provenance_source_adapter'}
        component.update(peak_owner_schedule_complete=included,peak_owner_schedule_required=included,
                         peak_scope='named execution owner union'if included else'separate source/evaluator domain; partial and excluded from deployment peak')
    report['full17axis_admitted']=True
    report['source_owner_witness_sha256']=hashlib.sha256(json.dumps(packet['owner_sources'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    report['historical_incomplete_coverage']=dict(v5=deepcopy(report['legacy_reference']['coverage']),v2='peak source-owner schedule incomplete; old reports remain unchanged')
    return report


def validate_source_owned_cost_report(report,packet,*,seed,index,original_rows):
    expected=derive_source_owned_cost_report(packet,seed=seed,index=index,original_rows=original_rows)
    if not _same(report,expected):raise ValueError('source-owned cost report differs from authenticated execution')
    return expected
