"""
Peak Memory Analyzer v3 — Batch Analysis Mode
==============================================
Extended Phase 4.3 memory analysis with batch processing and risk scoring.

Features:
- Batch analysis of multiple model candidates
- Risk scoring based on arena/DARM ratio
- JSON and CSV report generation
- Integration with existing TFLite memory analyzer

Usage:
    from swarm_sense.analysis.peak_memory_analyzer_v3 import PeakMemoryAnalyzer

    analyzer = PeakMemoryAnalyzer()
    results = analyzer.analyze_candidates([
        "models/cnn1d_small.tflite",
        "models/dscnn_v2_small.tflite",
    ])
    print(results)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from swarm_sense.analysis.risk_scorer import MemoryRiskScorer
from swarm_sense.analysis.tflite_memory_analyzer import TFLiteModelInfo


# Default DRAM capacity for ESP32-S3 (bytes)
DEFAULT_DRAM_CAPACITY = 284 * 1024  # 284 KB


@dataclass
class CandidateAnalysis:
    """Analysis result for a single model candidate."""
    model_path: str
    model_name: str
    role_id: Optional[str]
    arena_request_bytes: int
    peak_tensor_bytes: int
    risk_score: int
    risk_label: str
    safe_margin_bytes: int
    fits_esp32s3: bool
    file_size_bytes: int
    suggested_opts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model_path": self.model_path,
            "model_name": self.model_name,
            "role_id": self.role_id,
            "arena_request_bytes": self.arena_request_bytes,
            "peak_tensor_bytes": self.peak_tensor_bytes,
            "risk_score": self.risk_score,
            "risk_label": self.risk_label,
            "safe_margin_bytes": self.safe_margin_bytes,
            "fits_esp32s3": self.fits_esp32s3,
            "file_size_bytes": self.file_size_bytes,
            "suggested_opts": self.suggested_opts,
        }


class PeakMemoryAnalyzer:
    """
    Batch peak memory analyzer for TFLite model candidates.

    Usage:
        analyzer = PeakMemoryAnalyzer()
        df = analyzer.analyze_candidates([
            "models/cnn1d_small.tflite",
            "models/dscnn_v2_small.tflite",
        ])
        analyzer.generate_reports(df, output_dir="reports/")
    """

    def __init__(self, dram_capacity: int = DEFAULT_DRAM_CAPACITY):
        """
        Initialize analyzer.

        Args:
            dram_capacity: DRAM capacity in bytes. Defaults to 284 KB (ESP32-S3).
        """
        self.dram_capacity = dram_capacity
        self.scorer = MemoryRiskScorer(dram_capacity=dram_capacity)

    def analyze_single(self, model_path: str, role_id: str | None = None) -> CandidateAnalysis:
        """
        Analyze a single model candidate.

        Args:
            model_path: Path to .tflite model file.
            role_id: Optional role identifier.

        Returns:
            CandidateAnalysis with memory metrics and risk score.
        """
        model_info = TFLiteModelInfo.from_file(model_path)
        arena_estimate = model_info.estimate_tflm_arena_requirements()
        arena_request = arena_estimate["estimated_min_arena_bytes"]
        peak_tensor = model_info.get_peak_activation_bytes()

        risk = self.scorer.score(arena_request)
        fits_esp32s3, _ = model_info.would_fit_in_esp32s3_dram(dram_kb=self.dram_capacity / 1024)

        suggestions = self.scorer.suggest_optimizations(current_arena=arena_request)
        suggested_opts = [s["optimization"] for s in suggestions if s.get("applicable", True)]

        model_name = Path(model_path).stem

        return CandidateAnalysis(
            model_path=str(Path(model_path).resolve()),
            model_name=model_name,
            role_id=role_id,
            arena_request_bytes=arena_request,
            peak_tensor_bytes=peak_tensor,
            risk_score=risk.score,
            risk_label=risk.label,
            safe_margin_bytes=risk.safe_margin_bytes,
            fits_esp32s3=fits_esp32s3,
            file_size_bytes=model_info.file_size_bytes,
            suggested_opts=suggested_opts,
        )

    def analyze_candidates(self, model_paths: list[str]) -> pd.DataFrame:
        """
        Analyze multiple model candidates in batch.

        Args:
            model_paths: List of paths to .tflite model files.

        Returns:
            DataFrame with analysis results for each candidate.
        """
        results = []
        for path in model_paths:
            try:
                analysis = self.analyze_single(path)
                results.append(analysis.to_dict())
            except Exception as e:
                results.append({
                    "model_path": str(Path(path).resolve()),
                    "model_name": Path(path).stem,
                    "role_id": None,
                    "arena_request_bytes": 0,
                    "peak_tensor_bytes": 0,
                    "risk_score": -1,
                    "risk_label": "error",
                    "safe_margin_bytes": 0,
                    "fits_esp32s3": False,
                    "file_size_bytes": 0,
                    "suggested_opts": [],
                    "error": str(e),
                })

        return pd.DataFrame(results)

    def generate_json_report(self, df: pd.DataFrame, output_path: str | Path) -> None:
        """
        Generate JSON report from analysis DataFrame.

        Args:
            df: DataFrame from analyze_candidates.
            output_path: Output JSON file path.
        """
        output_path = Path(output_path)
        report = {
            "summary": {
                "total_candidates": len(df),
                "safe_count": int((df["risk_score"] == 0).sum()),
                "warning_count": int((df["risk_score"] == 1).sum()),
                "critical_count": int((df["risk_score"] == 2).sum()),
                "fits_esp32s3_count": int(df["fits_esp32s3"].sum()),
            },
            "candidates": df.to_dict(orient="records"),
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

    def generate_csv_report(self, df: pd.DataFrame, output_path: str | Path) -> None:
        """
        Generate CSV report from analysis DataFrame.

        Args:
            df: DataFrame from analyze_candidates.
            output_path: Output CSV file path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    def generate_reports(
        self,
        df: pd.DataFrame,
        output_dir: str | Path,
        prefix: str = "peak_memory_batch",
    ) -> dict[str, Path]:
        """
        Generate both JSON and CSV reports.

        Args:
            df: DataFrame from analyze_candidates.
            output_dir: Output directory for reports.
            prefix: Filename prefix for reports.

        Returns:
            Dict with paths to generated JSON and CSV files.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / f"{prefix}_report.json"
        csv_path = output_dir / f"{prefix}_report.csv"

        self.generate_json_report(df, json_path)
        self.generate_csv_report(df, csv_path)

        return {
            "json": json_path,
            "csv": csv_path,
        }

    def print_summary(self, df: pd.DataFrame) -> None:
        """Print human-readable summary of batch analysis."""
        print("\n" + "=" * 70)
        print("Peak Memory Analyzer v3 — Batch Analysis Summary")
        print("=" * 70)

        if df.empty:
            print("No candidates analyzed.")
            return

        print(f"\nTotal candidates: {len(df)}")
        print(f"  Safe (risk=0):     {(df['risk_score'] == 0).sum()}")
        print(f"  Warning (risk=1): {(df['risk_score'] == 1).sum()}")
        print(f"  Critical (risk=2): {(df['risk_score'] == 2).sum()}")
        print(f"\nFits ESP32-S3 DRAM: {df['fits_esp32s3'].sum()} / {len(df)}")

        if "error" in df.columns:
            errors = df[df["error"].notna()]
            if not errors.empty:
                print(f"\nErrors: {len(errors)}")
                for _, row in errors.iterrows():
                    print(f"  - {row['model_name']}: {row['error']}")

        print("\n" + "-" * 70)
        print("Detailed Results:")
        print("-" * 70)

        for _, row in df.iterrows():
            if "error" in df.columns and pd.notna(row.get("error")):
                continue
            status = "PASS" if row["fits_esp32s3"] else "FAIL"
            print(f"\n{row['model_name']}: [{status}]")
            print(f"  Arena: {row['arena_request_bytes']:,} B ({row['arena_request_bytes']/1024:.1f} KB)")
            print(f"  Peak Tensor: {row['peak_tensor_bytes']:,} B ({row['peak_tensor_bytes']/1024:.1f} KB)")
            print(f"  Risk: {row['risk_label']} ({row['risk_score']})")
            print(f"  Safe Margin: {row['safe_margin_bytes']:,} B ({row['safe_margin_bytes']/1024:.1f} KB)")
            if row.get("suggested_opts"):
                print(f"  Suggested: {', '.join(row['suggested_opts'][:3])}")

        print("\n" + "=" * 70 + "\n")


def analyze_batch(model_paths: list[str]) -> pd.DataFrame:
    """
    Convenience function for batch analysis.

    Args:
        model_paths: List of model file paths.

    Returns:
        DataFrame with analysis results.
    """
    analyzer = PeakMemoryAnalyzer()
    return analyzer.analyze_candidates(model_paths)
