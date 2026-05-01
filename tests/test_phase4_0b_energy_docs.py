"""Tests for Phase 4.0b energy documentation."""
import os

def test_energy_risk_note_exists():
    assert os.path.isfile('docs/planning/phase4_0b_energy_claim_risk_note.md')

def test_energy_model_exists():
    assert os.path.isfile('docs/planning/phase4_0b_energy_model.md')

def test_energy_estimate_exists():
    assert os.path.isfile('docs/planning/phase4_0b_energy_estimate.md')

def test_power_measurement_plan_exists():
    assert os.path.isfile('docs/planning/phase4_0b_power_measurement_plan.md')

def test_energy_literature_exists():
    assert os.path.isfile('docs/planning/phase4_0b_energy_literature.md')

def test_energy_model_defines_E_raw():
    with open('docs/planning/phase4_0b_energy_model.md') as f:
        content = f.read()
    assert 'E_raw' in content

def test_energy_model_defines_E_local():
    with open('docs/planning/phase4_0b_energy_model.md') as f:
        content = f.read()
    assert 'E_local' in content

def test_energy_claim_risk_note_has_bold_language():
    with open('docs/planning/phase4_0b_energy_claim_risk_note.md') as f:
        content = f.read()
    assert 'cannot claim' in content.lower() or 'can not claim' in content.lower()

def test_power_plan_has_joulescope_or_equivalent():
    with open('docs/planning/phase4_0b_power_measurement_plan.md') as f:
        content = f.read()
    assert 'joulescope' in content.lower() or 'otii' in content.lower() or 'ppk' in content.lower()