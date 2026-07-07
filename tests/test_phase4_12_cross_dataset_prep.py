"""Phase 4.12 cross-dataset preparation tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_mhealth_data_accessible():
    path = "/home/appuser/projects/datasets/MHEALTH/MHEALTHDATASET"
    assert os.path.isdir(path), f"MHEALTH data not found: {path}"
    import glob
    logs = glob.glob(f"{path}/*.log")
    assert len(logs) >= 10, f"Expected >=10 MHEALTH log files, found {len(logs)}"
    print(f"MHEALTH: {len(logs)} log files found")

def test_mhealth_parser_imports():
    from swarm_sense.datasets.parsers.mhealth import MHEALTHParser
    print("MHEALTHParser imported OK")

def test_mhealth_config_exists():
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_12_mhealth_realdata.yaml"
    assert os.path.exists(path), f"MHEALTH config not found: {path}"

def test_pamap2_still_works():
    import sys
    sys.path.insert(0, '/home/appuser/projects/AutoRole')
    from swarm_sense.datasets.parsers.pamap2 import parse_pamap2_dat
    from pathlib import Path
    raw = parse_pamap2_dat(Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol'))
    subjects = sorted(set(raw['subject_id']))
    assert len(subjects) >= 8, f"Expected >=8 PAMAP2 subjects, got {len(subjects)}"
    print(f"PAMAP2: {len(subjects)} subjects OK")

if __name__ == "__main__":
    test_mhealth_data_accessible()
    test_mhealth_parser_imports()
    test_mhealth_config_exists()
    test_pamap2_still_works()
    print("All cross-dataset prep tests passed")