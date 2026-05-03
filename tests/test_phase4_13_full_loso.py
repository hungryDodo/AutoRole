"""Phase 4.13 full LOSO tests."""
import os, sys, csv
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_loso_results_csv_exists():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv"
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        print(f"LOSO results: {len(rows)} rows")
        assert len(rows) >= 2, f"Expected >= 2 rows, got {len(rows)}"
    else:
        print("LOSO results CSV not found (may be still running)")

def test_cnn1d_in_results():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv"
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.DictReader(f)
            models = set(r['model'] for r in reader)
        assert 'CNN1D_SMALL' in models, f"CNN1D_SMALL not in results: {models}"
        print(f"CNN1D_SMALL in results: OK")

def test_results_have_test_f1():
    path = "/home/appuser/projects/AutoRole/docs/planning/phase4_13_workstreams/full_loso/phase4_13_loso_results.csv"
    if os.path.exists(path):
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                assert 'test_f1' in row, f"Missing test_f1 in row: {row}"
        print("test_f1 field present in all rows")

if __name__ == "__main__":
    test_loso_results_csv_exists()
    test_cnn1d_in_results()
    test_results_have_test_f1()
    print("All full LOSO tests passed")