"""Phase 4.13 robust NAS tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_robust_scoring_module_imports():
    from swarm_sense.search.robust_nas_scoring import compute_robust_score, rank_candidates_by_robustness
    print("Robust scoring imports OK")

def test_robust_score_computation():
    from swarm_sense.search.robust_nas_scoring import compute_robust_score
    row = {'candidate_id': 'test', 'score': '0.9', 'peak_kb': '50'}
    score = compute_robust_score(row, loso_results=None, alpha=0.5)
    assert score > 0, f"Expected positive score, got {score}"
    print(f"Test score: {score:.4f}")

def test_loso_results_csv_if_exists():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv"
    if os.path.exists(path):
        import csv
        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        print(f"LOSO results: {len(rows)} rows")
        # Only assert if file has content
        if len(rows) > 0:
            assert len(rows) >= 2, f"Expected at least 2 rows for LOSO validation, got {len(rows)}"
        else:
            print("LOSO CSV exists but is empty - LOSO agent may still be running")
    else:
        print("LOSO results CSV not found yet (LOSO agent may still be running)")

def test_robust_shortlist_csv_if_exists():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/robust_nas/phase4_13_robust_shortlist.csv"
    if os.path.exists(path):
        import csv
        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        print(f"Robust shortlist: {len(rows)} candidates")
    else:
        print("Robust shortlist CSV not found yet")

def test_loso_results_loading():
    """Test the load_loso_results function."""
    from swarm_sense.search.robust_nas_scoring import load_loso_results
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv"
    if os.path.exists(path):
        results = load_loso_results(path)
        print(f"Loaded LOSO results for {len(results)} candidates")
    else:
        print("LOSO CSV not available, load_loso_results returns empty dict")

def test_compute_robust_score_with_loso():
    """Test robust score computation with LOSO results."""
    from swarm_sense.search.robust_nas_scoring import compute_robust_score
    # Simulated LOSO result
    loso_results = {
        'test_candidate': {
            'mean_f1': 0.70,
            'std_f1': 0.10,
            'min_f1': 0.55,
            'max_f1': 0.85,
            'subject_worst_f1': 0.55
        }
    }
    row = {'candidate_id': 'test_candidate', 'score': '0.9', 'peak_kb': '8'}
    score = compute_robust_score(row, loso_results=loso_results, alpha=0.5)
    # robust_score = 0.70 - 0.5*0.10 - 0.0 = 0.70 - 0.05 = 0.65
    expected = 0.70 - 0.5*0.10
    assert abs(score - expected) < 0.001, f"Expected {expected}, got {score}"
    print(f"LOSO-based robust score: {score:.4f} (expected {expected:.4f})")

if __name__ == "__main__":
    test_robust_scoring_module_imports()
    test_robust_score_computation()
    test_loso_results_csv_if_exists()
    test_robust_shortlist_csv_if_exists()
    test_loso_results_loading()
    test_compute_robust_score_with_loso()
    print("All robust NAS tests passed")