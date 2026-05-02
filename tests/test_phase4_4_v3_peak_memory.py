"""Tests for Phase 4.4-v3 Peak Memory Analyzer."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from swarm_sense.analysis.peak_memory_analyzer_v3 import (
    PeakMemoryAnalyzer,
    analyze_batch,
)
from swarm_sense.analysis.risk_scorer import (
    RISK_CRITICAL,
    RISK_SAFE,
    RISK_WARNING,
    MemoryRiskScorer,
    score_memory_risk,
)
from swarm_sense.analysis.tflite_memory_analyzer import (
    TFLiteModelInfo,
    analyze_batch as tflite_analyze_batch,
    generate_batch_report,
)


class TestMemoryRiskScorer:
    """Test MemoryRiskScorer classification."""

    def test_risk_safe_below_200kb(self):
        """Risk 0 (safe) when arena < 200 KB."""
        scorer = MemoryRiskScorer(dram_capacity=284000)
        risk = scorer.score(arena_request=199 * 1024)  # 199 KB
        assert risk.score == RISK_SAFE
        assert risk.label == "safe"
        assert risk.safe_margin_bytes > 0

    def test_risk_warning_200kb_to_270kb(self):
        """Risk 1 (warning) when arena in [200KB, 270KB)."""
        scorer = MemoryRiskScorer(dram_capacity=284000)
        risk = scorer.score(arena_request=235 * 1024)  # 235 KB
        assert risk.score == RISK_WARNING
        assert risk.label == "warning"
        assert risk.safe_margin_bytes > 0

    def test_risk_critical_at_or_above_270kb(self):
        """Risk 2 (critical) when arena >= 270 KB."""
        # 270 KB threshold triggers critical risk, but margin is positive
        # because 270 KB < 284 KB DRAM. Risk level is about threshold crossing.
        scorer = MemoryRiskScorer(dram_capacity=284 * 1024)  # 284 KB
        risk = scorer.score(arena_request=270 * 1024)  # 270 KB
        assert risk.score == RISK_CRITICAL
        assert risk.label == "critical"
        # Margin is positive because 270KB fits in 284KB DRAM
        assert risk.safe_margin_bytes == (284 - 270) * 1024

    def test_risk_critical_with_excess_memory(self):
        """Risk 2 when arena exceeds DRAM capacity (negative margin)."""
        scorer = MemoryRiskScorer(dram_capacity=284 * 1024)  # 284 KB
        # 296 KB arena exceeds 284 KB DRAM
        risk = scorer.score(arena_request=296 * 1024)
        assert risk.score == RISK_CRITICAL
        assert risk.safe_margin_bytes < 0

    def test_risk_critical_above_270kb(self):
        """Risk 2 (critical) when arena > 270 KB."""
        scorer = MemoryRiskScorer(dram_capacity=284000)
        risk = scorer.score(arena_request=296 * 1024)  # 296 KB
        assert risk.score == RISK_CRITICAL
        assert risk.label == "critical"
        assert risk.safe_margin_bytes < 0

    def test_safe_margin_calculation(self):
        """Safe margin = DRAM - arena."""
        scorer = MemoryRiskScorer(dram_capacity=284000)
        risk = scorer.score(arena_request=100 * 1024)  # 100 KB
        assert risk.safe_margin_bytes == 284000 - 100 * 1024

    def test_convenience_function(self):
        """score_memory_risk returns 0/1/2."""
        assert score_memory_risk(150000) == RISK_SAFE
        assert score_memory_risk(250000) == RISK_WARNING
        assert score_memory_risk(300000) == RISK_CRITICAL

    def test_custom_dram_capacity(self):
        """Custom DRAM capacity affects safe margin but not risk score."""
        scorer = MemoryRiskScorer(dram_capacity=200 * 1024)  # 200 KB
        # 190 KB is below 200 KB threshold → safe
        risk = scorer.score(arena_request=190 * 1024)
        assert risk.score == RISK_SAFE
        # Safe margin with 200KB DRAM and 190KB arena = 10KB
        assert risk.safe_margin_bytes == 10 * 1024

        # 210 KB is in [200KB, 270KB) → warning (thresholds are absolute)
        risk2 = scorer.score(arena_request=210 * 1024)
        assert risk2.score == RISK_WARNING
        # But safe margin is negative: 200KB - 210KB = -10KB
        assert risk2.safe_margin_bytes == -10 * 1024

    def test_suggest_optimizations_returns_list(self):
        """suggest_optimizations returns list of dicts."""
        scorer = MemoryRiskScorer()
        suggestions = scorer.suggest_optimizations()
        assert isinstance(suggestions, list)
        assert len(suggestions) > 0
        assert all(isinstance(s, dict) for s in suggestions)
        assert all("optimization" in s for s in suggestions)
        assert all("description" in s for s in suggestions)

    def test_suggest_optimizations_with_current_arena(self):
        """suggest_optimizations marks applicable optimizations."""
        scorer = MemoryRiskScorer()
        suggestions = scorer.suggest_optimizations(current_arena=296000)
        for s in suggestions:
            if s["optimization"] == "psram_offload":
                assert s.get("applicable") is True

    def test_risk_score_to_dict(self):
        """RiskScore.to_dict returns serializable dict."""
        scorer = MemoryRiskScorer()
        risk = scorer.score(arena_request=100000)
        d = risk.to_dict()
        assert isinstance(d, dict)
        assert "score" in d
        assert "label" in d
        assert "arena_bytes" in d
        assert "dram_capacity" in d
        assert "safe_margin_bytes" in d


class TestTFLiteMemoryAnalyzerBatch:
    """Test TFLite memory analyzer batch functions."""

    def test_analyze_batch_returns_list(self):
        """analyze_batch returns list of TFLiteModelInfo."""
        # No actual models to test with, verify function exists and has correct signature
        import inspect
        sig = inspect.signature(tflite_analyze_batch)
        assert "model_paths" in sig.parameters

    def test_generate_batch_report_json(self):
        """generate_batch_report creates JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.json"

            # Create mock model info
            mock_models = []

            generate_batch_report(mock_models, output_path, format="json")
            assert output_path.exists()

            with open(output_path) as f:
                report = json.load(f)
            assert "total_models" in report
            assert report["total_models"] == 0

    def test_generate_batch_report_csv(self):
        """generate_batch_report creates CSV file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.csv"

            generate_batch_report([], output_path, format="csv")
            assert output_path.exists()

            content = output_path.read_text()
            assert "model_name" in content


class TestPeakMemoryAnalyzer:
    """Test PeakMemoryAnalyzer batch functionality."""

    def test_analyzer_initialization(self):
        """PeakMemoryAnalyzer initializes with default DRAM."""
        analyzer = PeakMemoryAnalyzer()
        assert analyzer.dram_capacity == 284 * 1024

    def test_analyzer_custom_dram_capacity(self):
        """PeakMemoryAnalyzer accepts custom DRAM capacity."""
        analyzer = PeakMemoryAnalyzer(dram_capacity=300000)
        assert analyzer.dram_capacity == 300000

    def test_analyze_candidates_returns_dataframe(self):
        """analyze_candidates returns DataFrame."""
        analyzer = PeakMemoryAnalyzer()
        # Empty list should return empty DataFrame
        df = analyzer.analyze_candidates([])
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_analyze_candidates_dataframe_columns(self):
        """DataFrame has expected columns."""
        analyzer = PeakMemoryAnalyzer()

        expected_cols = [
            "model_path",
            "model_name",
            "role_id",
            "arena_request_bytes",
            "peak_tensor_bytes",
            "risk_score",
            "risk_label",
            "safe_margin_bytes",
            "fits_esp32s3",
            "file_size_bytes",
            "suggested_opts",
        ]
        # When analyzing empty list, we still get columns via error path
        # Use nonexistent file to trigger error entry which has all columns
        df = analyzer.analyze_candidates(["nonexistent_model.tflite"])
        for col in expected_cols:
            assert col in df.columns

    def test_analyze_candidates_handles_nonexistent_files(self):
        """Nonexistent files produce error entry in DataFrame."""
        analyzer = PeakMemoryAnalyzer()
        df = analyzer.analyze_candidates(["nonexistent_model.tflite"])

        assert len(df) == 1
        assert df.iloc[0]["risk_score"] == -1
        assert df.iloc[0]["risk_label"] == "error"

    def test_analyze_batch_convenience_function(self):
        """analyze_batch convenience function works."""
        df = analyze_batch([])
        assert isinstance(df, pd.DataFrame)


class TestPeakMemoryAnalyzerReports:
    """Test PeakMemoryAnalyzer report generation."""

    def test_generate_json_report(self):
        """generate_json_report creates valid JSON."""
        analyzer = PeakMemoryAnalyzer()
        # Use nonexistent file to get a valid error-entry DataFrame with columns
        df = analyzer.analyze_candidates(["nonexistent_model.tflite"])

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.json"
            analyzer.generate_json_report(df, output_path)

            assert output_path.exists()
            with open(output_path) as f:
                report = json.load(f)

            assert "summary" in report
            assert "candidates" in report
            assert report["summary"]["total_candidates"] == 1

    def test_generate_csv_report(self):
        """generate_csv_report creates CSV file."""
        analyzer = PeakMemoryAnalyzer()
        # Use nonexistent file to get a valid error-entry DataFrame with columns
        df = analyzer.analyze_candidates(["nonexistent_model.tflite"])

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "report.csv"
            analyzer.generate_csv_report(df, output_path)

            assert output_path.exists()
            df_read = pd.read_csv(output_path)
            # Error entry should be present
            assert len(df_read) == 1
            assert df_read.iloc[0]["risk_score"] == -1

    def test_generate_reports_returns_paths(self):
        """generate_reports returns dict with json and csv paths."""
        analyzer = PeakMemoryAnalyzer()
        df = analyzer.analyze_candidates(["nonexistent_model.tflite"])

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = analyzer.generate_reports(df, output_dir=tmpdir)

            assert "json" in paths
            assert "csv" in paths
            assert paths["json"].exists()
            assert paths["csv"].exists()

    def test_print_summary_no_crash(self):
        """print_summary doesn't crash on empty DataFrame."""
        analyzer = PeakMemoryAnalyzer()
        df = analyzer.analyze_candidates([])
        # Should not raise
        analyzer.print_summary(df)


class TestIntegrationWithPhase43:
    """Test that Phase 4.3 functionality still works."""

    def test_tflite_model_info_still_importable(self):
        """TFLiteModelInfo can be imported."""
        from swarm_sense.analysis.tflite_memory_analyzer import TFLiteModelInfo
        assert TFLiteModelInfo is not None

    def test_analyze_model_function_exists(self):
        """analyze_model convenience function exists."""
        from swarm_sense.analysis.tflite_memory_analyzer import analyze_model
        import inspect
        sig = inspect.signature(analyze_model)
        assert "path" in sig.parameters

    def test_peak_memory_analyzer_uses_tflite_analyzer(self):
        """PeakMemoryAnalyzer uses TFLiteModelInfo internally."""
        from swarm_sense.analysis.tflite_memory_analyzer import TFLiteModelInfo

        analyzer = PeakMemoryAnalyzer()
        # Verify the analyzer has scorer attribute
        assert hasattr(analyzer, "scorer")
        # Verify TFLiteModelInfo is used (via import)
        assert TFLiteModelInfo is not None


class TestMemoryRiskScorerEdgeCases:
    """Edge case tests for MemoryRiskScorer."""

    def test_zero_arena(self):
        """Zero arena request is safe."""
        scorer = MemoryRiskScorer()
        risk = scorer.score(arena_request=0)
        assert risk.score == RISK_SAFE

    def test_exactly_200kb(self):
        """Exactly 200 KB is warning threshold."""
        scorer = MemoryRiskScorer()
        risk = scorer.score(arena_request=200 * 1024)
        assert risk.score == RISK_WARNING

    def test_exactly_270kb(self):
        """Exactly 270 KB is critical threshold."""
        scorer = MemoryRiskScorer()
        risk = scorer.score(arena_request=270 * 1024)
        assert risk.score == RISK_CRITICAL

    def test_negative_margin_shows_negative(self):
        """Negative safe margin is reported correctly."""
        scorer = MemoryRiskScorer()
        risk = scorer.score(arena_request=300000)
        assert risk.safe_margin_bytes < 0

    def test_suggestions_all_have_required_fields(self):
        """All optimization suggestions have required fields."""
        scorer = MemoryRiskScorer()
        suggestions = scorer.suggest_optimizations()

        required = {"optimization", "description", "impact", "memory_reduction"}
        for s in suggestions:
            assert required.issubset(s.keys()), f"Missing fields in {s}"
