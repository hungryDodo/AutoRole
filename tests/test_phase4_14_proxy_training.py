"""Tests for Phase 4.14 proxy training results."""
import csv
from pathlib import Path


def test_proxy_results_exist():
    """File exists."""
    results_path = Path("docs/planning/phase4_14_workstreams/proxy_training/phase4_14_proxy_results.csv")
    assert results_path.exists(), f"Results not found at {results_path}"


def test_proxy_results_has_rows():
    """Results file has at least 5 data rows."""
    results_path = Path("docs/planning/phase4_14_workstreams/proxy_training/phase4_14_proxy_results.csv")
    with open(results_path, newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) >= 5, f"Expected >=5 rows, got {len(rows)}"


def test_cnn1d_small_in_results():
    """CNN1D_SMALL baseline is present in model_used column."""
    results_path = Path("docs/planning/phase4_14_workstreams/proxy_training/phase4_14_proxy_results.csv")
    with open(results_path, newline='') as f:
        reader = csv.DictReader(f)
        model_used = [row.get('model_used', '') for row in reader]
    assert "CNN1D_SMALL" in model_used, "CNN1D_SMALL baseline not found in model_used"


def test_top_candidates_have_valid_f1():
    """Top 5 candidates have val_f1 > 0."""
    results_path = Path("docs/planning/phase4_14_workstreams/proxy_training/phase4_14_proxy_results.csv")
    with open(results_path, newline='') as f:
        reader = csv.DictReader(f)
        rows = [{'candidate_id': r['candidate_id'], 'family': r['family'],
                 'status': r['status'], 'val_f1': float(r['val_f1']), 'model_used': r['model_used']}
                for r in csv.DictReader(f)]
    success_rows = [r for r in rows if r['status'] == 'success']
    success_rows.sort(key=lambda r: r['val_f1'], reverse=True)
    top5 = success_rows[:5]
    assert all(r['val_f1'] > 0 for r in top5), f"Top 5 should all have val_f1 > 0, got {[r['val_f1'] for r in top5]}"


def test_family_representation():
    """At least 2 distinct families present."""
    results_path = Path("docs/planning/phase4_14_workstreams/proxy_training/phase4_14_proxy_results.csv")
    with open(results_path, newline='') as f:
        reader = csv.DictReader(f)
        families = set(row['family'] for row in reader)
    assert len(families) >= 2, f"Expected >=2 families, got {len(families)}: {families}"