"""Tests for Phase 4.14 orchestrator infrastructure."""
from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Dict

import pytest

from swarm_sense.experiments.result_schema import ExperimentResult
from swarm_sense.experiments import job_matrix


# ---------------------------------------------------------------------------
# Result Schema Tests
# ---------------------------------------------------------------------------

def test_result_schema_fields():
    """Verify all required fields are present in ExperimentResult."""
    result = ExperimentResult(
        experiment_id="exp_test_001",
        candidate_id="CNN1D_SMALL",
        family="cnn1d",
    )
    # Check critical fields exist
    assert hasattr(result, "experiment_id")
    assert hasattr(result, "candidate_id")
    assert hasattr(result, "family")
    assert hasattr(result, "dataset")
    assert hasattr(result, "split_protocol")
    assert hasattr(result, "fold")
    assert hasattr(result, "seed")
    assert hasattr(result, "epochs")
    assert hasattr(result, "input_timesteps")
    assert hasattr(result, "input_channels")
    assert hasattr(result, "params")
    assert hasattr(result, "macs_est")
    assert hasattr(result, "peak_bytes_est")
    assert hasattr(result, "arena_kb_est")
    assert hasattr(result, "latency_us_known")
    assert hasattr(result, "latency_us_est")
    assert hasattr(result, "train_f1")
    assert hasattr(result, "val_f1")
    assert hasattr(result, "test_f1")
    assert hasattr(result, "macro_f1")
    assert hasattr(result, "accuracy")
    assert hasattr(result, "per_class_f1_json")
    assert hasattr(result, "status")
    assert hasattr(result, "error")
    assert hasattr(result, "runtime_sec")


def test_result_schema_to_dict():
    """Test roundtrip: dict -> ExperimentResult -> dict."""
    original = ExperimentResult(
        experiment_id="exp_001",
        candidate_id="dscnn_memsafe_tiny_stride4",
        family="dscnn",
        dataset="pamap2",
        split_protocol="subject_disjoint",
        fold=0,
        seed=1,
        epochs=5,
        input_timesteps=100,
        input_channels=27,
        params=12345,
        macs_est=1.5,
        peak_bytes_est=2.0,
        arena_kb_est=64.0,
        latency_us_known=85904.0,
        latency_us_est=86000.0,
        val_f1=0.9345,
        test_f1=0.9312,
        macro_f1=0.9312,
        accuracy=0.9312,
        per_class_f1_json='{"0":0.95,"1":0.92}',
        status="completed",
        runtime_sec=120.5,
    )
    d = original.to_dict()
    restored = ExperimentResult.from_dict(d)

    assert restored.experiment_id == original.experiment_id
    assert restored.candidate_id == original.candidate_id
    assert restored.family == original.family
    assert restored.dataset == original.dataset
    assert restored.split_protocol == original.split_protocol
    assert restored.fold == original.fold
    assert restored.seed == original.seed
    assert restored.epochs == original.epochs
    assert restored.params == original.params
    assert restored.val_f1 == original.val_f1
    assert restored.test_f1 == original.test_f1
    assert restored.macro_f1 == original.macro_f1
    assert restored.accuracy == original.accuracy
    assert restored.status == original.status
    assert restored.runtime_sec == original.runtime_sec


def test_csv_fieldnames_match():
    """Verify CSV fieldnames match the schema fields."""
    fieldnames = ExperimentResult.csv_fieldnames()
    expected = [
        "experiment_id", "candidate_id", "family", "dataset", "split_protocol", "fold", "seed",
        "epochs", "input_timesteps", "input_channels", "params", "macs_est", "peak_bytes_est",
        "arena_kb_est", "latency_us_known", "latency_us_est", "train_f1", "val_f1", "test_f1",
        "macro_f1", "accuracy", "per_class_f1_json", "status", "error", "runtime_sec",
    ]
    assert fieldnames == expected


# ---------------------------------------------------------------------------
# Job Matrix Tests
# ---------------------------------------------------------------------------

def test_job_matrix_load():
    """Test loading candidates from example CSV."""
    example_csv = Path(__file__).parent.parent / "docs/planning/phase4_14_workstreams/orchestrator/example_job_matrix.csv"

    if not example_csv.exists():
        pytest.skip(f"Example CSV not found: {example_csv}")

    candidates = job_matrix.load_candidates(str(example_csv))
    assert len(candidates) >= 10
    assert all("candidate_id" in c for c in candidates)
    assert all("family" in c for c in candidates)
    assert all("model_name" in c for c in candidates)


def test_generate_experiment_jobs():
    """Test job generation from candidates."""
    candidates = [
        {"candidate_id": "CNN1D_SMALL", "family": "cnn1d", "model_name": "CNN1D_SMALL", "model_config": {}},
        {"candidate_id": "dscnn_memsafe_tiny_stride4", "family": "dscnn", "model_name": "dscnn_memsafe_tiny_stride4", "model_config": {}},
    ]
    jobs = job_matrix.generate_experiment_jobs(
        candidates=candidates,
        seeds=[1, 2],
        epochs=5,
        max_jobs=None,
    )
    assert len(jobs) == 4  # 2 candidates x 2 seeds
    assert jobs[0]["experiment_id"] == "exp_0000_CNN1D_SMALL_s1"
    assert jobs[2]["candidate_id"] == "dscnn_memsafe_tiny_stride4"
    assert jobs[2]["seed"] == 1
    assert jobs[3]["seed"] == 2


def test_generate_experiment_jobs_max_jobs():
    """Test max_jobs limits job count."""
    candidates = [
        {"candidate_id": f"cand_{i}", "family": "test", "model_name": "test", "model_config": {}}
        for i in range(20)
    ]
    jobs = job_matrix.generate_experiment_jobs(
        candidates=candidates,
        seeds=[1],
        epochs=5,
        max_jobs=5,
    )
    assert len(jobs) == 5


def test_filter_completed_jobs():
    """Test filtering of completed jobs."""
    jobs = [
        {"experiment_id": "exp_001"},
        {"experiment_id": "exp_002"},
        {"experiment_id": "exp_003"},
    ]
    completed = {"exp_001", "exp_003"}
    remaining = job_matrix.filter_completed_jobs(jobs, completed)
    assert len(remaining) == 1
    assert remaining[0]["experiment_id"] == "exp_002"


# ---------------------------------------------------------------------------
# Module Import Test
# ---------------------------------------------------------------------------

def test_experiment_runner_imports():
    """Verify all required modules can be imported."""
    # These should not raise ImportError
    from swarm_sense.experiments.result_schema import ExperimentResult
    from swarm_sense.experiments import job_matrix
    from swarm_sense.experiments import experiment_runner
    from swarm_sense.training import train_pamap2

    # Verify key classes/functions accessible
    assert ExperimentResult is not None
    assert job_matrix.load_candidates is not None
    assert job_matrix.generate_experiment_jobs is not None
    assert experiment_runner.run_experiment is not None
    assert experiment_runner.run_batch is not None
    assert train_pamap2.train_model is not None


# ---------------------------------------------------------------------------
# CSV Roundtrip Test
# ---------------------------------------------------------------------------

def test_csv_write_read_roundtrip():
    """Test writing and reading ExperimentResult to CSV."""
    result = ExperimentResult(
        experiment_id="exp_csv_test",
        candidate_id="nas_rank01",
        family="nas_cnn1d",
        dataset="pamap2",
        split_protocol="subject_disjoint",
        fold=0,
        seed=42,
        epochs=10,
        input_timesteps=100,
        input_channels=27,
        params=5000,
        macs_est=1.2,
        val_f1=0.88,
        test_f1=0.865,
        macro_f1=0.865,
        accuracy=0.865,
        per_class_f1_json='{"0":0.9,"1":0.85}',
        status="completed",
        runtime_sec=95.3,
    )

    with tempfile.NamedTemporaryFile(mode="w", newline="", suffix=".csv", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=ExperimentResult.csv_fieldnames())
        writer.writeheader()
        writer.writerow(result.to_csv_row())
        csv_path = f.name

    # Read back
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["experiment_id"] == "exp_csv_test"
    assert rows[0]["candidate_id"] == "nas_rank01"
    assert rows[0]["family"] == "nas_cnn1d"
    assert rows[0]["status"] == "completed"
    assert float(rows[0]["val_f1"]) == 0.88
    assert float(rows[0]["runtime_sec"]) == 95.3

    Path(csv_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-q"])