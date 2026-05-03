import os

def test_mhealth_results_csv_exists():
    """Verify Phase 4.14 MHEALTH results CSV exists."""
    path = 'docs/planning/phase4_14_workstreams/mhealth/phase4_14_mhealth_results.csv'
    assert os.path.exists(path), f"Results CSV not found at {path}"


def test_both_models_tested():
    """Verify both CNN1D_SMALL and dscnn_memsafe_tiny_stride4 are present."""
    import csv
    path = 'docs/planning/phase4_14_workstreams/mhealth/phase4_14_mhealth_results.csv'
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    models = {r['model'] for r in rows}
    assert 'CNN1D_SMALL' in models, "CNN1D_SMALL not in results"
    assert 'dscnn_memsafe_tiny_stride4' in models, "dscnn not in results"
    assert len(rows) == 2, f"Expected 2 model results, got {len(rows)}"


def test_cnn1d_valid_f1():
    """CNN1D_SMALL test_f1 > 0.9 (Phase 4.13 achieved 0.9782 on subject 9)."""
    import csv
    path = 'docs/planning/phase4_14_workstreams/mhealth/phase4_14_mhealth_results.csv'
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['model'] == 'CNN1D_SMALL':
                f1 = float(row['test_f1'])
                assert f1 > 0.9, f"CNN1D_SMALL test_f1={f1:.4f} <= 0.9"
                return
    assert False, "CNN1D_SMALL not found in results"


def test_dscnn_valid_f1():
    """dscnn_memsafe_tiny_stride4 test_f1 > 0.8 (MHEALTH is harder for DSCNN)."""
    import csv
    path = 'docs/planning/phase4_14_workstreams/mhealth/phase4_14_mhealth_results.csv'
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['model'] == 'dscnn_memsafe_tiny_stride4':
                f1 = float(row['test_f1'])
                assert f1 > 0.8, f"dscnn test_f1={f1:.4f} <= 0.8"
                return
    assert False, "dscnn not found in results"


def test_models_comparable():
    """Both models within 0.20 F1 of each other (MHEALTH shows larger gap than PAMAP2)."""
    import csv
    path = 'docs/planning/phase4_14_workstreams/mhealth/phase4_14_mhealth_results.csv'
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = {r['model']: float(r['test_f1']) for r in reader}
    f1_cnn = rows['CNN1D_SMALL']
    f1_dscnn = rows['dscnn_memsafe_tiny_stride4']
    assert abs(f1_cnn - f1_dscnn) <= 0.20, \
        f"Model F1 differ by {abs(f1_cnn-f1_dscnn):.4f} (> 0.20): CNN1D={f1_cnn:.4f}, dscnn={f1_dscnn:.4f}"