"""
Memory Risk Scorer — Phase 4.4-v3
===================================
Scores memory risk for ESP32-S3 deployment based on arena requirements.

Risk Levels:
    0 (SAFE)    : arena < 200 KB — fits safely in internal DRAM
    1 (WARNING) : 200 KB <= arena < 270 KB — marginal, monitor closely
    2 (CRITICAL): arena >= 270 KB — exceeds internal DRAM capacity

ESP32-S3 Internal DRAM: ~284 KB
"""

from __future__ import annotations

from dataclasses import dataclass


# Risk level constants
RISK_SAFE = 0
RISK_WARNING = 1
RISK_CRITICAL = 2

RISK_LABELS = {
    RISK_SAFE: "safe",
    RISK_WARNING: "warning",
    RISK_CRITICAL: "critical",
}

# Thresholds in bytes
THRESHOLD_SAFE = 200 * 1024  # 200 KB
THRESHOLD_WARNING = 270 * 1024  # 270 KB


@dataclass
class RiskScore:
    """Risk score result with details."""
    score: int
    label: str
    arena_bytes: int
    dram_capacity: int
    safe_margin_bytes: int

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "label": self.label,
            "arena_bytes": self.arena_bytes,
            "dram_capacity": self.dram_capacity,
            "safe_margin_bytes": self.safe_margin_bytes,
        }


class MemoryRiskScorer:
    """
    Scores memory risk for ESP32-S3 deployment.

    Usage:
        scorer = MemoryRiskScorer()
        risk = scorer.score(arena_request=250000)  # 250 KB
        print(f"Risk: {risk.label} ({risk.score})")

        suggestions = scorer.suggest_optimizations()
    """

    DEFAULT_DRAM_CAPACITY = 284 * 1024  # 284 KB for ESP32-S3

    def __init__(self, dram_capacity: int | None = None):
        """
        Initialize scorer with DRAM capacity.

        Args:
            dram_capacity: DRAM capacity in bytes. Defaults to 284 KB (ESP32-S3).
        """
        self.dram_capacity = dram_capacity or self.DEFAULT_DRAM_CAPACITY

    def score(self, arena_request: int, dram_capacity: int | None = None) -> RiskScore:
        """
        Calculate risk score based on arena request vs DRAM capacity.

        Args:
            arena_request: Estimated arena size in bytes.
            dram_capacity: DRAM capacity in bytes. Defaults to initialized value.

        Returns:
            RiskScore with score (0/1/2), label, and margin info.
        """
        capacity = dram_capacity or self.dram_capacity

        if arena_request < THRESHOLD_SAFE:
            score = RISK_SAFE
        elif arena_request < THRESHOLD_WARNING:
            score = RISK_WARNING
        else:
            score = RISK_CRITICAL

        safe_margin = capacity - arena_request

        return RiskScore(
            score=score,
            label=RISK_LABELS[score],
            arena_bytes=arena_request,
            dram_capacity=capacity,
            safe_margin_bytes=safe_margin,
        )

    def suggest_optimizations(self, current_arena: int | None = None) -> list[dict]:
        """
        Return suggested optimizations for reducing memory footprint.

        Args:
            current_arena: Current arena size in bytes (optional).

        Returns:
            List of optimization suggestions with description and impact.
        """
        suggestions = [
            {
                "optimization": "int8_quantization",
                "description": "Convert model to INT8 quantization",
                "impact": "4x reduction in memory footprint",
                "memory_reduction": "75%",
                "notes": "Use tf.lite.Optimize.DEFAULT with int8 target type",
            },
            {
                "optimization": "layer_reduction",
                "description": "Reduce number of filters/channels in model",
                "impact": "2-4x reduction depending on architecture",
                "memory_reduction": "50-75%",
                "notes": "Requires model retraining",
            },
            {
                "optimization": "weight_pruning",
                "description": "Apply structured weight pruning",
                "impact": "20-50% reduction in model size",
                "memory_reduction": "20-50%",
                "notes": "UseMagnitudeStochasticPruning or similar",
            },
            {
                "optimization": "input_window_reduction",
                "description": "Reduce input sequence length",
                "impact": "Proportional reduction in activation memory",
                "memory_reduction": "Variable",
                "notes": "Requires model retraining with shorter window",
            },
            {
                "optimization": "psram_offload",
                "description": "Move cold tensors to PSRAM external memory",
                "impact": "Frees internal DRAM for hot tensors",
                "memory_reduction": "Variable",
                "notes": "Requires TFLM PSRAM support in build",
            },
            {
                "optimization": "arena_size_increase",
                "description": "Increase TFLM arena allocation",
                "impact": "May prevent allocation failures",
                "memory_reduction": "N/A",
                "notes": "Only works if DRAM physically available",
            },
        ]

        if current_arena is not None:
            for s in suggestions:
                s["applicable"] = self._is_optimization_applicable(s, current_arena)

        return suggestions

    def _is_optimization_applicable(self, suggestion: dict, current_arena: int) -> bool:
        """Check if an optimization is applicable given current arena size."""
        if suggestion["optimization"] == "psram_offload":
            return current_arena >= THRESHOLD_WARNING
        return True


def score_memory_risk(arena_request: int, dram_capacity: int = 284000) -> int:
    """
    Convenience function to calculate risk score.

    Args:
        arena_request: Arena request in bytes.
        dram_capacity: DRAM capacity in bytes. Defaults to 284000 (284 KB).

    Returns:
        Risk score: 0 (safe), 1 (warning), or 2 (critical).
    """
    scorer = MemoryRiskScorer(dram_capacity=dram_capacity)
    return scorer.score(arena_request).score
