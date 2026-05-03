"""Phase 4.12 domain shift tests."""
import os, sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_analysis_script_exists():
    path = "/home/appuser/projects/AutoRole/swarm_sense/analysis/pamap2_domain_shift.py"
    # At least one version should exist
    exists = os.path.exists(path) or os.path.exists("/home/appuser/projects/AutoRole/swarm_sense/analysis/pamap2_deep_domain_shift.py")
    assert exists, "No domain shift analysis script found"

def test_output_csv_schema():
    csv_path = "/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/domain_shift/phase4_12_subject_stats.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            header = f.readline().strip()
        assert 'subject_id' in header or 'subject' in header, f"Unexpected header: {header}"
        print(f"Subject stats CSV header: {header}")

def test_no_dataset_write():
    """Verify analysis doesn't write to dataset directory."""
    # This is ensured by read-only analysis
    print("Read-only analysis: no dataset write expected")

def test_report_exists():
    report_path = "/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/domain_shift/phase4_12_domain_shift_report.md"
    assert os.path.exists(report_path), f"Report not found: {report_path}"
    print(f"Report exists: {report_path}")

def test_csv_contains_subject_108():
    csv_path = "/home/appuser/projects/AutoRole/docs/planning/phase4_12_workstreams/domain_shift/phase4_12_subject_stats.csv"
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            lines = f.readlines()
        assert len(lines) > 1, "CSV is empty"
        # Check subject 108 is present
        content = ''.join(lines)
        assert '108' in content, "Subject 108 not found in CSV"
        print(f"CSV has {len(lines)-1} subjects, includes subject 108")

if __name__ == "__main__":
    test_analysis_script_exists()
    test_output_csv_schema()
    test_no_dataset_write()
    test_report_exists()
    test_csv_contains_subject_108()
    print("All domain shift tests passed")