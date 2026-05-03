"""Phase 4.10 PAMAP2 parser tests."""
import os, sys

def test_autorole_data_root_set():
    assert os.environ.get("AUTOROLE_DATA_ROOT"), "AUTOROLE_DATA_ROOT not set"

def test_pamap2_protocol_dir_exists():
    d = "/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol"
    assert os.path.isdir(d), f"Protocol dir not found: {d}"

def test_pamap2_subjects_exist():
    d = "/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol"
    subjects = [f for f in os.listdir(d) if f.startswith("subject") and f.endswith(".dat")]
    assert len(subjects) >= 9, f"Expected 9+ subjects, found {len(subjects)}"

def test_pamap2_can_read_first_line():
    d = "/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol"
    subjects = sorted([f for f in os.listdir(d) if f.startswith("subject") and f.endswith(".dat")])
    first_subject = subjects[0]
    path = os.path.join(d, first_subject)
    with open(path, 'r') as f:
        line = f.readline()
    assert len(line) > 0, "Empty first line"
    print(f"First line of {first_subject}: {line[:80]}...")

if __name__ == "__main__":
    try:
        import pytest
        pytest.main([__file__, "-q"])
    except ImportError:
        test_autorole_data_root_set()
        test_pamap2_protocol_dir_exists()
        test_pamap2_subjects_exist()
        test_pamap2_can_read_first_line()
        print("All tests passed")