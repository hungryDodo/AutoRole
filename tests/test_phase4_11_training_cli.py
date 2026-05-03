"""Phase 4.11 training CLI tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_train_pamap2_imports():
    """Test train_pamap2 module can be imported."""
    from swarm_sense.training import train_pamap2
    print("train_pamap2 imported OK")

def test_candidate_list_exists():
    """Verify candidate list exists."""
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_10_workstreams/nas_config/phase4_10_candidate_train_list.csv"
    assert os.path.exists(path), f"Candidate CSV not found: {path}"

def test_dataset_config_exists():
    """Verify dataset config exists."""
    path = "/home/appuser/projects/AutoRole/swarm_sense/experiments/configs/phase4_10_pamap2_realdata.yaml"
    assert os.path.exists(path), f"Dataset config not found: {path}"

if __name__ == "__main__":
    test_train_pamap2_imports()
    test_candidate_list_exists()
    test_dataset_config_exists()
    print("All tests passed")
