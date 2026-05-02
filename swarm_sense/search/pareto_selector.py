"""Multi-objective Pareto selection for NAS (AutoRole Phase 4.4-v3).

This module implements Pareto-based multi-objective optimization for
selecting optimal model configurations across competing objectives
such as accuracy, memory, latency, and flash size.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Callable
from enum import Enum
import numpy as np


class ObjectiveDirection(Enum):
    """Optimization direction for objectives."""
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class ModelState(Enum):
    """Model profiling/progress state for NAS pipeline.

    accuracy_unknown: New model, not yet profiled (server training pending)
    board_pending: Sent to Windows ESP32-S3 for testing
    memory_pass: Peak memory < 128KB, eligible for board testing
    memory_blocked: Peak memory > 128KB, not selectable for board
    board_priority_baseline: High priority for immediate board testing (peak < 16KB)
    """
    ACCURACY_UNKNOWN = "accuracy_unknown"
    BOARD_PENDING = "board_pending"
    MEMORY_PASS = "memory_pass"
    MEMORY_BLOCKED = "memory_blocked"
    BOARD_PRIORITY_BASELINE = "board_priority_baseline"


@dataclass
class Candidate:
    """A candidate model configuration with objectives."""

    config: Dict[str, Any]
    objectives: Dict[str, float]
    state: ModelState = ModelState.ACCURACY_UNKNOWN

    @property
    def model_id(self) -> str:
        """Get the model ID from the config."""
        return self.config.get("model_id", "unknown")

    @property
    def peak_memory_kb(self) -> Optional[float]:
        """Get peak memory in KB if available."""
        return self.objectives.get("peak_memory_kb") or self.objectives.get("memory_kb")

    @property
    def is_memory_safe(self) -> bool:
        """Check if model is memory-safe (< 128KB)."""
        peak = self.peak_memory_kb
        return peak is not None and peak < 128.0

    @property
    def is_board_blocked(self) -> bool:
        """Check if model is blocked from board testing."""
        return self.state == ModelState.MEMORY_BLOCKED

    def memory_bonus(self) -> float:
        """Calculate memory bonus for scoring.

        Returns:
            +0.1 for peak < 64KB, +0.05 for peak < 128KB, 0 otherwise.
        """
        peak = self.peak_memory_kb
        if peak is None:
            return 0.0
        if peak < 64.0:
            return 0.1
        if peak < 128.0:
            return 0.05
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "config": self.config,
            "objectives": self.objectives,
            "model_id": self.model_id,
            "state": self.state.value,
        }


@dataclass
class ObjectiveSpec:
    """Specification for a single objective."""

    name: str
    direction: str  # "maximize" or "minimize"
    weight: float = 1.0
    threshold: Optional[float] = None  # Optional hard constraint


class ParetoSelector:
    """Multi-objective Pareto selection.

    Supports selection of non-dominated candidates across multiple
    competing objectives (e.g., accuracy vs memory vs latency).
    """

    # Memory threshold for blocking models from board testing
    MEMORY_BLOCK_THRESHOLD_KB = 128.0
    # Memory threshold for board priority baseline
    BOARD_PRIORITY_THRESHOLD_KB = 16.0

    def __init__(
        self,
        objectives: Optional[List[ObjectiveSpec]] = None,
        epsilon: float = 1e-6,
    ):
        """Initialize the Pareto selector.

        Args:
            objectives: List of objective specifications.
            epsilon: Small value for floating point comparison tolerance.
        """
        self.objectives = objectives or self._default_objectives()
        self.epsilon = epsilon

    def _default_objectives(self) -> List[ObjectiveSpec]:
        """Get default objectives for model selection.

        Returns:
            List of default objective specifications.
        """
        return [
            ObjectiveSpec(name="accuracy", direction="maximize", weight=1.0),
            ObjectiveSpec(name="memory_kb", direction="minimize", weight=0.5),
            ObjectiveSpec(name="latency_ms", direction="minimize", weight=0.3),
            ObjectiveSpec(name="flash_kb", direction="minimize", weight=0.3),
        ]

    def filter_memory_safe(
        self,
        candidates: List["Candidate"],
        threshold_kb: float = MEMORY_BLOCK_THRESHOLD_KB,
    ) -> List["Candidate"]:
        """Filter candidates by memory safety threshold.

        Args:
            candidates: List of candidates to filter.
            threshold_kb: Memory threshold in KB (default 128KB).

        Returns:
            Candidates with peak memory below threshold.
        """
        safe = []
        for cand in candidates:
            peak = cand.peak_memory_kb
            if peak is not None and peak < threshold_kb:
                safe.append(cand)
            elif peak is None:
                # If memory not yet measured, include optimistically
                safe.append(cand)
        return safe

    def exclude_blocked(
        self,
        candidates: List["Candidate"],
    ) -> List["Candidate"]:
        """Exclude models explicitly marked as memory_blocked.

        Args:
            candidates: List of candidates.

        Returns:
            Candidates that are not memory_blocked.
        """
        return [c for c in candidates if c.state != ModelState.MEMORY_BLOCKED]

    def select_board_candidates(
        self,
        candidates: List["Candidate"],
        k: int = 5,
    ) -> List["Candidate"]:
        """Select candidates for immediate board testing.

        Prioritizes:
        1. board_priority_baseline models (peak < 16KB)
        2. memory_pass models (peak < 128KB, not yet tested)

        Args:
            candidates: List of candidates.
            k: Maximum number to select.

        Returns:
            Selected candidates for board testing.
        """
        # Separate by priority
        baseline = [c for c in candidates if c.state == ModelState.BOARD_PRIORITY_BASELINE]
        memory_pass = [c for c in candidates if c.state == ModelState.MEMORY_PASS]
        pending = [c for c in candidates if c.state == ModelState.BOARD_PENDING]
        unknown = [c for c in candidates if c.state == ModelState.ACCURACY_UNKNOWN]

        selected = []

        # Always include baseline models first
        for c in baseline:
            if len(selected) < k:
                selected.append(c)

        # Then memory_pass models
        for c in memory_pass:
            if len(selected) < k:
                selected.append(c)

        # Then pending (already sent to board)
        for c in pending:
            if len(selected) < k:
                selected.append(c)

        # Finally unknown if we need more
        for c in unknown:
            if len(selected) < k and c.is_memory_safe:
                selected.append(c)

        return selected[:k]

    def score_with_memory_bonus(
        self,
        cand: "Candidate",
        objectives: Optional[List[str]] = None,
    ) -> float:
        """Calculate weighted score including memory bonus.

        Score = accuracy + (128KB - peak_bytes)/128KB * memory_bonus

        Memory bonus: +0.1 for peak < 64KB, +0.05 for peak < 128KB

        Args:
            cand: Candidate to score.
            objectives: List of objective names to consider.

        Returns:
            Weighted score including memory bonus (higher is better).
        """
        base_score = self.weighted_score(cand, objectives)

        # Add memory bonus
        memory_bonus = cand.memory_bonus()

        return base_score + memory_bonus

    def dominates(
        self,
        cand: Candidate,
        other: Candidate,
        objectives: Optional[List[str]] = None,
    ) -> bool:
        """Check if cand dominates other (Pareto dominance).

        cand dominates other if cand is better or equal in all objectives
        and strictly better in at least one.

        Args:
            cand: Candidate being checked as dominant.
            other: Candidate being checked as dominated.
            objectives: List of objective names to consider (default: all).

        Returns:
            True if cand dominates other.
        """
        if objectives is None:
            objectives = [obj.name for obj in self.objectives]

        all_ge = True
        any_gt = False

        for obj_spec in self.objectives:
            if obj_spec.name not in objectives:
                continue

            cand_val = cand.objectives.get(obj_spec.name)
            other_val = other.objectives.get(obj_spec.name)

            # Skip if either value is None (not comparable)
            if cand_val is None or other_val is None:
                continue

            # Get direction
            if obj_spec.direction == "maximize":
                ge = cand_val >= other_val - self.epsilon
                gt = cand_val > other_val + self.epsilon
            else:  # minimize
                ge = cand_val <= other_val + self.epsilon
                gt = cand_val < other_val - self.epsilon

            if not ge:
                all_ge = False
            if gt:
                any_gt = True

        return all_ge and any_gt

    def is_dominated(
        self,
        cand: Candidate,
        others: List[Candidate],
        objectives: Optional[List[str]] = None,
    ) -> bool:
        """Check if candidate is dominated by any in others.

        Args:
            cand: Candidate to check.
            others: List of other candidates to check against.
            objectives: List of objective names to consider.

        Returns:
            True if cand is dominated by any other candidate.
        """
        for other in others:
            if other is cand:
                continue
            if self.dominates(other, cand, objectives):
                return True
        return False

    def pareto_frontier(
        self,
        candidates: List[Candidate],
        objectives: Optional[List[str]] = None,
    ) -> List[Candidate]:
        """Compute the Pareto frontier (non-dominated candidates).

        Args:
            candidates: List of candidates.
            objectives: List of objective names to consider (default: all).

        Returns:
            List of non-dominated candidates.
        """
        frontier = []
        for cand in candidates:
            if not self.is_dominated(cand, candidates, objectives):
                frontier.append(cand)
        return frontier

    def select_pareto(
        self,
        candidates: List[Candidate],
        objectives: Optional[List[str]] = None,
    ) -> List[Candidate]:
        """Select Pareto-optimal candidates.

        This is an alias for pareto_frontier().

        Args:
            candidates: List of candidates.
            objectives: List of objective names to consider.

        Returns:
            List of Pareto-optimal candidates.
        """
        return self.pareto_frontier(candidates, objectives)

    def filter_by_constraints(
        self,
        candidates: List[Candidate],
    ) -> List[Candidate]:
        """Filter candidates by hard constraints (thresholds).

        Args:
            candidates: List of candidates.

        Returns:
            Candidates that satisfy all hard constraints.
        """
        filtered = []
        for cand in candidates:
            satisfies_all = True
            for obj_spec in self.objectives:
                if obj_spec.threshold is None:
                    continue
                val = cand.objectives.get(obj_spec.name)
                if val is None:
                    continue
                if obj_spec.direction == "maximize":
                    if val < obj_spec.threshold:
                        satisfies_all = False
                        break
                else:  # minimize
                    if val > obj_spec.threshold:
                        satisfies_all = False
                        break
            if satisfies_all:
                filtered.append(cand)
        return filtered

    def weighted_score(
        self,
        cand: Candidate,
        objectives: Optional[List[str]] = None,
    ) -> float:
        """Calculate weighted score for a candidate.

        The score is a weighted combination of normalized objectives.

        Args:
            cand: Candidate to score.
            objectives: List of objective names to consider.

        Returns:
            Weighted score (higher is better).
        """
        if objectives is None:
            objectives = [obj_spec.name for obj_spec in self.objectives]

        # Get min/max for normalization
        values = []
        for obj_spec in self.objectives:
            if obj_spec.name not in objectives:
                continue
            val = cand.objectives.get(obj_spec.name)
            if val is None:
                return float('-inf')
            values.append((obj_spec, val))

        if not values:
            return float('-inf')

        # Calculate weighted score
        score = 0.0
        for obj_spec, val in values:
            # Normalize to [0, 1] based on a reasonable range
            # This is a simplified normalization; in practice you'd use
            # the actual min/max across all candidates
            if obj_spec.direction == "maximize":
                # For accuracy: assume range [0, 1]
                normalized = max(0.0, min(1.0, val))
            else:
                # For cost metrics: assume range [0, max_value]
                # normalized = 1 - min(1.0, val / max_value)
                normalized = 1.0 / (1.0 + val * 0.01)  # Simple decay

            score += obj_spec.weight * normalized

        return score

    def select_top_k(
        self,
        candidates: List[Candidate],
        k: int,
        objectives: Optional[List[str]] = None,
    ) -> List[Candidate]:
        """Select top-K candidates using weighted scoring.

        Args:
            candidates: List of candidates.
            k: Number of candidates to select.
            objectives: List of objective names to consider.

        Returns:
            Top-K candidates sorted by weighted score.
        """
        scored = []
        for cand in candidates:
            score = self.weighted_score(cand, objectives)
            scored.append((score, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [cand for _, cand in scored[:k]]


def candidates_from_dicts(
    configs: List[Dict[str, Any]],
    objectives: Dict[str, float],
) -> List[Candidate]:
    """Create Candidate objects from config dicts with shared objectives.

    Args:
        configs: List of model config dictionaries.
        objectives: Dictionary of objective values (shared across configs).

    Returns:
        List of Candidate objects.
    """
    return [
        Candidate(config=cfg, objectives=dict(objectives))
        for cfg in configs
    ]


def candidates_from_profiles(
    profiles: List[Dict[str, Any]],
) -> List[Candidate]:
    """Create Candidate objects from profile dictionaries.

    Each profile should contain both 'config' and 'objectives' fields,
    or objectives should be at the top level.

    Args:
        profiles: List of profile dictionaries.

    Returns:
        List of Candidate objects.
    """
    candidates = []
    for p in profiles:
        if "config" in p and "objectives" in p:
            config = p["config"]
            objectives = p["objectives"]
        else:
            # Assume all fields except known config fields are objectives
            config = {
                k: v for k, v in p.items()
                if k in ["model_id", "architecture", "head_type", "head_channels",
                         "backbone_channels", "backbone_depth", "dtype"]
            }
            objectives = {
                k: v for k, v in p.items()
                if k not in config
            }
        candidates.append(Candidate(config=config, objectives=objectives))
    return candidates


if __name__ == "__main__":
    # Quick sanity check
    selector = ParetoSelector()

    # Create sample candidates
    candidates = [
        Candidate(
            config={"model_id": "A", "accuracy": 0.9},
            objectives={"accuracy": 0.9, "memory_kb": 100, "latency_ms": 10},
        ),
        Candidate(
            config={"model_id": "B", "accuracy": 0.85},
            objectives={"accuracy": 0.85, "memory_kb": 50, "latency_ms": 5},
        ),
        Candidate(
            config={"model_id": "C", "accuracy": 0.92},
            objectives={"accuracy": 0.92, "memory_kb": 150, "latency_ms": 15},
        ),
        Candidate(
            config={"model_id": "D", "accuracy": 0.88},
            objectives={"accuracy": 0.88, "memory_kb": 80, "latency_ms": 8},
        ),
    ]

    frontier = selector.pareto_frontier(candidates)
    print(f"Pareto frontier: {[c.model_id for c in frontier]}")
