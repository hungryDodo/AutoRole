"""Tests for Phase 4.14 Robust LOSO Evaluation Results."""
import os
import pytest
import csv


RESULTS_PATH = "/home/appuser/projects/AutoRole/docs/planning/phase4_14_workstreams/robust_loso/phase4_14_robust_loso_results.csv"


class TestLOSOResults:
    @pytest.fixture(autouse=True)
    def setup(self):
        """Load results once for all tests."""
        self.results_path = RESULTS_PATH
        self.results = []
        if os.path.exists(self.results_path):
            with open(self.results_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["val_f1"] = float(row["val_f1"])
                    row["test_f1"] = float(row["test_f1"])
                    row["fold"] = int(row["fold"])
                    self.results.append(row)

    def test_loso_results_exist(self):
        """File phase4_14_robust_loso_results.csv must exist."""
        assert os.path.exists(self.results_path), (
            f"LOSO results not found at {self.results_path}"
        )

    def test_loso_has_baselines(self):
        """CNN1D_SMALL and dscnn_memsafe_tiny_stride4 must be present."""
        assert len(self.results) > 0, "No results loaded"
        models = set(r["model"] for r in self.results)
        assert "CNN1D_SMALL" in models, "CNN1D_SMALL baseline missing"
        assert "dscnn_memsafe_tiny_stride4" in models, (
            "dscnn_memsafe_tiny_stride4 baseline missing"
        )

    def test_loso_has_multiple_folds(self):
        """Must have at least 2 folds."""
        assert len(self.results) > 0, "No results loaded"
        folds = set(r["fold"] for r in self.results)
        assert len(folds) >= 2, f"Only {len(folds)} fold(s), need >= 2"

    def test_loso_has_multiple_models(self):
        """Must have at least 2 models evaluated."""
        assert len(self.results) > 0, "No results loaded"
        models = set(r["model"] for r in self.results)
        assert len(models) >= 2, f"Only {len(models)} model(s), need >= 2"

    def test_cnn1d_has_valid_f1(self):
        """CNN1D_SMALL must have val_f1 > 0 across all folds."""
        assert len(self.results) > 0, "No results loaded"
        cnn_results = [r for r in self.results if r["model"] == "CNN1D_SMALL"]
        assert len(cnn_results) > 0, "CNN1D_SMALL has no results"
        for r in cnn_results:
            assert r["val_f1"] > 0, (
                f"CNN1D_SMALL fold {r['fold']} has invalid val_f1={r['val_f1']}"
            )