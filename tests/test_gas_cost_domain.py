from copy import deepcopy
from pathlib import Path

import pytest

from autorole.models.gas_cost_domain import (
    AXES, COMPONENT_IDS, DOMAIN_KEYS, assess_cost_readiness, audit_cost_domain_source,
    validate_cost_domain,
)
from autorole.models.gas_cost_domain import _buffer_assignment_audit


ROOT = Path(__file__).resolve().parents[1]


def domain():
    components = []
    for identifier in sorted(COMPONENT_IDS):
        components.append({"id": identifier, "domain": "deployment", "owner": "operator",
                           "source": "src/autorole/models/gas_costs_v5.py", "symbol": "gas_costs_v5._derive_v5",
                           "multiplicity": "per rollout", "axes": [AXES[0]], "required_evidence": ["executed record"]})
    return {"schema": "autorole.gas-deployment-cost-domain.v1",
            "status": "PROSPECTIVE_DOMAIN_SPEC_NOT_EVIDENCE_CLOSURE",
            "scientific_protocol": "configs/tasks/gas_paid_context_integrated_pilot_v1.yaml",
            "scientific_commit": "50bad072", "axes": list(AXES), "input_contract": {"rollout": "actual"},
            "domains": {key: key for key in DOMAIN_KEYS}, "components": components,
            "closure_rules": ["all actual axes complete"], "exclusions": ["not evidence closure"]}


def test_domain_rejects_deleted_component_and_axis():
    bad = domain(); bad["components"].pop()
    with pytest.raises(ValueError): validate_cost_domain(bad)
    bad = domain(); bad["axes"] = bad["axes"][:-1]
    with pytest.raises(ValueError): validate_cost_domain(bad)


def test_source_anchors_and_current_buffer_gap_are_auditable():
    audit = audit_cost_domain_source(domain(), ROOT)
    assert audit["source_catalogue_available"]
    assert len(audit["source_anchors"]) == len(COMPONENT_IDS)
    gap = audit["buffer_gap_audit"]
    assert gap["auditable"] and gap["assignments"]
    assert all(row["values"] for row in gap["assignments"])
    assert not gap["completion_path_implemented"]


def test_buffer_audit_marks_dynamic_or_mutating_gap_changes_unknown(tmp_path):
    source = tmp_path / "gas_costs_v5.py"
    source.write_text("""\
def _derive_v5():
    axes = {\"buffer_reads_writes_bytes\": {\"missing_components\": [\"x\"]}}
    axes[\"buffer_reads_writes_bytes\"][\"missing_components\"].clear()
""", encoding="utf-8")
    audit = _buffer_assignment_audit(source)
    assert not audit["auditable"]
    assert audit["unknown_patterns"]


def test_missing_source_cannot_be_ready():
    bad = domain(); bad["components"][0]["source"] = "missing.py"
    audit = audit_cost_domain_source(bad, ROOT)
    assert not audit["source_catalogue_available"]
    outcome = assess_cost_readiness(bad, [], audit, {"complete_catalogue": True})
    assert not outcome["scientific_pilot_ready"]


def test_definition_cannot_upgrade_v5_or_forged_coverage():
    prospective = domain()
    prospective["status"] = "complete"
    with pytest.raises(ValueError): validate_cost_domain(prospective)
    audit = audit_cost_domain_source(domain(), ROOT)
    forged = {"axes": {axis: {"complete": True, "missing_components": []} for axis in AXES}}
    with pytest.raises(ValueError): assess_cost_readiness(domain(), [forged], audit, {"complete": True})


def test_dynamic_axis_replacement_is_not_a_static_nonempty_list_proof(tmp_path):
    source=tmp_path/'gas_costs_v5.py'
    source.write_text('''def _derive_v5():
    axes['buffer_reads_writes_bytes']['missing_components']=['x']
    axes['peak_live_buffers']['missing_components']=['y']
    for axis in axes:
        axes[axis]['missing_components']=[]
''')
    assert _buffer_assignment_audit(source)['auditable']is False


@pytest.mark.parametrize('replacement',[
    "axes['buffer_reads_writes_bytes']['missing_components'][:] = []",
    "axes['buffer_reads_writes_bytes'] = {'missing_components': []}",
])
def test_destructive_slice_or_whole_axis_replacement_is_unknown(tmp_path,replacement):
    source=tmp_path/'gas_costs_v5.py'
    source.write_text("def _derive_v5():\n    axes['buffer_reads_writes_bytes']['missing_components']=['x']\n    axes['peak_live_buffers']['missing_components']=['y']\n    "+replacement+'\n')
    audit=_buffer_assignment_audit(source)
    assert audit['auditable']is False and audit['unknown_patterns']
