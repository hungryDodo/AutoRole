"""Phase 4.10 NAS candidate config tests."""
import os, csv

def test_candidate_csv_exists():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_10_workstreams/nas_config/phase4_10_candidate_train_list.csv"
    assert os.path.exists(path), f"Candidate CSV not found: {path}"

def test_cnn1d_small_in_list():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_10_workstreams/nas_config/phase4_10_candidate_train_list.csv"
    with open(path) as f:
        reader = csv.DictReader(f)
        ids = [row['candidate_id'] for row in reader]
    assert 'CNN1D_SMALL' in ids, f"CNN1D_SMALL not in candidate list: {ids}"

def test_at_least_10_candidates():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_10_workstreams/nas_config/phase4_10_candidate_train_list.csv"
    with open(path) as f:
        reader = csv.DictReader(f)
        ids = list(reader)
    assert len(ids) >= 10, f"Expected at least 10 candidates, got {len(ids)}"

if __name__ == "__main__":
    try:
        import pytest
        pytest.main([__file__, "-q"])
    except ImportError:
        test_candidate_csv_exists()
        test_cnn1d_small_in_list()
        test_at_least_10_candidates()
        print("All tests passed")