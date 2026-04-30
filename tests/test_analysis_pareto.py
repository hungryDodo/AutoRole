"""Tests for swarm_sense.experiments.analysis.pareto."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import pytest

# Make the package importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swarm_sense.experiments.analysis.pareto import (
    detect_phase24,
    detect_phase245,
    normalize_phase24,
    normalize_phase245,
    compute_best_rows,
    compute_pareto_frontier,
    is_dominated,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: list, fieldnames: list) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# test_normalize_results
# ---------------------------------------------------------------------------

def test_normalize_results():
    """Tiny CSV input, check output has source_type column."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Write a minimal batch_summary.csv with one successful run
        run_dir = tmpdir / "run_001_mlp_label_only"
        run_dir.mkdir()
        results_csv = run_dir / "results.csv"
        with results_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["representation", "top_k",
                                                    "estimated_bits_per_window", "accuracy", "macro_f1"])
            writer.writeheader()
            writer.writerow({
                "representation": "label_only",
                "top_k": "1",
                "estimated_bits_per_window": "3.0",
                "accuracy": "0.5",
                "macro_f1": "0.45",
            })

        batch_csv = tmpdir / "batch_summary.csv"
        write_csv(batch_csv, [
            {"model": "mlp", "representation": "label_only",
             "status": "success", "out_dir": str(run_dir)},
        ], ["model", "representation", "status", "out_dir"])

        rows = normalize_phase24(batch_csv)
        assert len(rows) == 1
        assert rows[0]["source_type"] == "single_node_batch"
        assert rows[0]["model"] == "mlp"
        assert rows[0]["representation"] == "label_only"
        assert rows[0]["macro_f1"] == 0.45
        assert rows[0]["estimated_bits_per_window"] == 3.0


# ---------------------------------------------------------------------------
# test_pareto_frontier
# ---------------------------------------------------------------------------

def test_pareto_frontier():
    """Known pareto points, check correct identification."""
    rows = [
        # (bits, f1) — A: (1, 0.9), B: (2, 0.8), C: (1.5, 0.85), D: (0.5, 0.5)
        {"source_type": "single_node_batch", "model": "m1",
         "representation": "r1", "estimated_bits_per_window": 1.0,
         "macro_f1": 0.9, "num_params": None},
        {"source_type": "single_node_batch", "model": "m2",
         "representation": "r2", "estimated_bits_per_window": 2.0,
         "macro_f1": 0.8, "num_params": None},
        {"source_type": "multinode_rd", "model": None,
         "representation": "r3", "estimated_bits_per_window": 1.5,
         "macro_f1": 0.85, "num_params": None},
        {"source_type": "single_node_batch", "model": "m4",
         "representation": "r4", "estimated_bits_per_window": 0.5,
         "macro_f1": 0.5, "num_params": None},
    ]
    pareto = compute_pareto_frontier(rows)
    # (1.0, 0.9) and (0.5, 0.5) should be Pareto-optimal
    # (2.0, 0.8) is dominated by (1.5, 0.85) — no, 0.85 < 0.8? Wait:
    # Actually (2.0, 0.8) is NOT dominated by (1.5, 0.85) since 0.85 >= 0.8 but 1.5 < 2 (bits is better)
    # Let me reconsider:
    # A=(1,0.9): dominates nothing strictly higher bits
    # B=(2,0.8): dominated by C=(1.5,0.85) since 0.85 >= 0.8 AND 1.5 < 2
    # C=(1.5,0.85): dominated by A=(1,0.9) since 0.9 >= 0.85 AND 1 < 1.5
    # D=(0.5,0.5): nothing dominates it (no row has <= 0.5 bits and >= 0.5 f1)
    # So Pareto: A=(1,0.9) and D=(0.5,0.5)

    pareto_f1s = {r["macro_f1"] for r in pareto}
    assert 0.9 in pareto_f1s
    assert 0.5 in pareto_f1s
    assert len(pareto) == 2


def test_is_dominated():
    row = {"macro_f1": 0.8, "estimated_bits_per_window": 10.0}
    assert is_dominated(row, {"macro_f1": 0.8, "estimated_bits_per_window": 5.0}) is True
    assert is_dominated(row, {"macro_f1": 0.9, "estimated_bits_per_window": 5.0}) is True
    assert is_dominated(row, {"macro_f1": 0.8, "estimated_bits_per_window": 10.0}) is False
    assert is_dominated(row, {"macro_f1": 0.7, "estimated_bits_per_window": 5.0}) is False


# ---------------------------------------------------------------------------
# test_missing_optional_fields
# ---------------------------------------------------------------------------

def test_missing_optional_fields():
    """num_params missing, should not crash."""
    rows = [
        {"source_type": "single_node_batch", "model": "mlp",
         "representation": "label_only", "estimated_bits_per_window": 3.0,
         "macro_f1": 0.45, "num_params": None},
        {"source_type": "multinode_rd", "model": None,
         "representation": "topk_logits", "estimated_bits_per_window": 105.0,
         "macro_f1": 0.5, "num_params": None},
    ]
    # Just verify these don't crash
    best = compute_best_rows(rows)
    pareto = compute_pareto_frontier(rows)
    assert len(best) == 2
    assert len(pareto) >= 0  # at least doesn't crash


# ---------------------------------------------------------------------------
# test_tiny_csv_generates_report
# ---------------------------------------------------------------------------

def test_tiny_csv_generates_report():
    """Minimal CSV produces analysis_report.md."""
    from swarm_sense.experiments.analysis.pareto import main

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create a minimal phase2.4 batch summary + run dir
        run_dir = tmpdir / "run_001_mlp_label_only"
        run_dir.mkdir()
        results_csv = run_dir / "results.csv"
        with results_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["representation", "top_k",
                                                    "estimated_bits_per_window", "accuracy", "macro_f1"])
            writer.writeheader()
            writer.writerow({
                "representation": "label_only",
                "top_k": "1",
                "estimated_bits_per_window": "3.0",
                "accuracy": "0.5",
                "macro_f1": "0.45",
            })

        batch_csv = tmpdir / "batch_summary.csv"
        write_csv(batch_csv, [
            {"model": "mlp", "representation": "label_only",
             "status": "success", "out_dir": str(run_dir)},
        ], ["model", "representation", "status", "out_dir"])

        out_dir = tmpdir / "output"
        out_dir.mkdir()

        # Patch argv to run main()
        argv_backup = sys.argv
        try:
            sys.argv = [
                "pareto.py",
                "--phase24", str(batch_csv),
                "--out", str(out_dir),
            ]
            main()
        finally:
            sys.argv = argv_backup

        report = out_dir / "analysis_report.md"
        assert report.exists(), "analysis_report.md was not created"
        content = report.read_text()
        assert "Phase 2.5 Pareto Analysis Report" in content