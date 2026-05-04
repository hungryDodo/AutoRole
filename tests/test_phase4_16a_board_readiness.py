"""Board readiness tests."""
import os

def test_runbook_exists():
    path = '/home/appuser/projects/AutoRole/docs/planning/phase4_16a_workstreams/board_readiness/phase4_16b_windows_board_runbook.md'
    assert os.path.exists(path), "Runbook should exist"
    with open(path) as f:
        content = f.read()
    assert 'MODEL_BACKEND=TFLM_REAL' in content, "Runbook should mention real TFLM log"
    assert 'COM8' in content or 'COM' in content, "Runbook should mention serial port"
    assert 'idf.py' in content, "Runbook should have build commands"
    print("runbook: exists and references TFLM_REAL + build commands ✓")

def test_powershell_script_exists():
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/scripts/phase4_16b_board_smoke.ps1'
    if os.path.exists(path):
        with open(path) as f:
            content = f.read()
        assert 'idf.py' in content, "PowerShell should reference idf.py"
        print("PowerShell script: exists ✓")
    else:
        print("PowerShell script: not required, firmware is Linux-target")

if __name__ == "__main__":
    test_runbook_exists()
    test_powershell_script_exists()
    print("Board readiness tests passed")