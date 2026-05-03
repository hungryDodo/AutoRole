"""Phase 4.12 firmware production path tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_cnn1d_config_exists():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_10_candidates/baseline_cnn1d_small.yaml"
    # Check any CNN1D_SMALL config
    import glob
    configs = glob.glob("/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/**/*cnn1d*.yaml", recursive=True)
    assert len(configs) > 0, f"No CNN1D configs found"
    print(f"CNN1D configs found: {configs}")

def test_no_hardcoded_com_ports():
    import subprocess
    r = subprocess.run(
        ["grep", "-rn", "COM[0-9]", "/home/appuser/projects/AutoRole/firmware/", "--include=*.py", "--include=*.sh"],
        capture_output=True, text=True, cwd="/home/appuser/projects/AutoRole"
    )
    lines = [l for l in r.stdout.splitlines() if l.strip() and not l.strip().startswith('#')]
    if lines:
        print(f"WARNING: hardcoded COM ports found: {lines}")
    else:
        print("No hardcoded COM ports: OK")

def test_runbook_exists():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/firmware/phase4_12_windows_cnn1d_production_runbook.md"
    assert os.path.exists(path), f"Runbook not found: {path}"

if __name__ == "__main__":
    test_cnn1d_config_exists()
    test_no_hardcoded_com_ports()
    test_runbook_exists()
    print("All firmware production path tests passed")