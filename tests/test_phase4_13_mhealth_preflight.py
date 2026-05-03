"""Phase 4.13 MHEALTH preflight tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_mhealth_config_exists():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_13_mhealth_subject_disjoint.yaml"
    assert os.path.exists(path), f"MHEALTH config not found: {path}"

def test_mhealth_data_accessible():
    path = "/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET"
    assert os.path.isdir(path), f"MHEALTH data not accessible: {path}"
    import glob
    logs = glob.glob(f"{path}/*.log")
    assert len(logs) >= 10, f"Expected >= 10 MHEALTH logs, found {len(logs)}"
    print(f"MHEALTH logs: {len(logs)}")

def test_mhealth_parser_imports():
    from swarm_sense.datasets.parsers.mhealth import MHEALTHParser
    print(f"MHEALTHParser: {MHEALTHParser}")

def test_mhealth_can_read_first_line():
    path = "/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET/mHealth_subject1.log"
    with open(path) as f:
        line = f.readline()
    assert len(line) > 0, "Empty first line"
    print(f"MHEALTH first line length: {len(line)} chars")

if __name__ == "__main__":
    test_mhealth_config_exists()
    test_mhealth_data_accessible()
    test_mhealth_parser_imports()
    test_mhealth_can_read_first_line()
    print("All MHEALTH preflight tests passed")