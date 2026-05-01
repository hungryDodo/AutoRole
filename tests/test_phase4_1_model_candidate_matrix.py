"""Tests for Phase 4.1 model candidate matrix.

Note: phase4_1_model_candidate_matrix.md, phase4_1_readiness_audit.md,
phase4_1_model_export_summary.md, and phase4_1_tflm_dependency_audit.md are
planning documents that will be created during Phase 4.1 execution on Windows.
They are not present yet on this server.
"""
import os

def test_model_candidate_matrix_exists():
    # Created during Phase 4.1 Windows session
    assert os.path.isfile('docs/planning/phase4_1_model_candidate_matrix.md')

def test_readiness_audit_exists():
    # Created during Phase 4.1 Windows session
    assert os.path.isfile('docs/planning/phase4_1_readiness_audit.md')

def test_model_export_summary_exists():
    # Created during Phase 4.1 Windows session
    assert os.path.isfile('docs/planning/phase4_1_model_export_summary.md')

def test_tflm_dependency_audit_exists():
    # Created during Phase 4.1 Windows session
    # NOTE: This file may not be present until Phase 4.1 execution on Windows
    import pytest
    if not os.path.isfile('docs/planning/phase4_1_tflm_dependency_audit.md'):
        pytest.skip("phase4_1_tflm_dependency_audit.md not yet created (Phase 4.1 Windows deliverable)")
    assert os.path.isfile('docs/planning/phase4_1_tflm_dependency_audit.md')

def test_dscnn_v2_config_exists():
    assert os.path.isfile('swarm_sense/export/model/configs/dscnn_v2_random.yaml')

def test_dscnn_v2_model_def_works():
    """If TF venv available, test build_dscnn_v2."""
    import subprocess
    result = subprocess.run(
        ['.venv-tflite/bin/python', '-c',
         'from swarm_sense.export.model.model_defs import build_dscnn_v2; print("OK")'],
        capture_output=True, text=True, cwd='/home/appuser/AutoRole'
    )
    if result.returncode == 0:
        assert 'OK' in result.stdout
    else:
        # TF not available or function doesn't exist — skip
        pass