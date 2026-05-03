"""Staged search pipeline for memory-aware NAS (AutoRole Phase 4.4-v3).

This module implements a multi-stage search pipeline that progressively
narrows down the search space through increasingly expensive evaluations:

Stage 1: Static graph prefilter (no inference, just graph analysis)
Stage 2: Surrogate cost model (peak memory + FLOPs estimate)
Stage 3: Accuracy/F1 estimation from server-side training
Stage 4: Board calibration (Windows ESP32-S3)
Stage 5: Pareto selection with memory-safe scoring
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Tuple
from enum import Enum
import logging

from .role_head_search import (
    RoleHeadSearchSpace,
    RoleHeadConfig,
    estimate_role_head_params,
    estimate_flash_size,
)
from .memory_budget import MemoryBudget, MemoryBudget
from .pareto_selector import (
    ParetoSelector,
    Candidate,
    ObjectiveSpec,
    ModelState,
)

logger = logging.getLogger(__name__)


class SearchStage(Enum):
    """Enumeration of search stages."""
    STAGE1_PREFILTER = "stage1_prefilter"
    STAGE2_SURROGATE = "stage2_surrogate"
    STAGE3_SERVER_TRAIN = "stage3_server_train"
    STAGE4_BOARD_CALIBRATE = "stage4_board_calibrate"
    STAGE5_PARETO = "stage5_pareto"


@dataclass
class StageResult:
    """Result from a single search stage."""
    stage: SearchStage
    candidates_in: List[Candidate]
    candidates_out: List[Candidate]
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def filter_ratio(self) -> float:
        """Ratio of candidates that passed the stage."""
        if not self.candidates_in:
            return 0.0
        return len(self.candidates_out) / len(self.candidates_in)


@dataclass
class StagedSearch:
    """Staged search pipeline for memory-aware NAS.

    The pipeline progressively filters candidates through increasingly
    expensive evaluation stages.
    """

    budget: MemoryBudget
    selector: ParetoSelector

    # Stage configuration
    stage1_max_candidates: int = 1000  # No limit, just static analysis
    stage2_top_k: int = 100  # Keep top K after surrogate
    stage3_top_k: int = 20  # Keep top K after server training
    stage4_top_k: int = 5  # Keep top K after board calibration

    # Callback hooks for actual execution (to be provided by user)
    stage3_train_fn: Optional[Callable] = None  # Server-side training function
    stage4_calibrate_fn: Optional[Callable] = None  # Board calibration function

    # 128KB threshold for memory blocking
    MEMORY_BLOCK_THRESHOLD_KB = 128.0
    # 16KB threshold for board priority baseline
    BOARD_PRIORITY_THRESHOLD_KB = 16.0

    def __post_init__(self):
        """Initialize the staged search."""
        if self.budget is None:
            self.budget = MemoryBudget.esp32s3_default()
        if self.selector is None:
            self.selector = ParetoSelector()

    def stage1_prefilter(
        self,
        candidates: List[Candidate],
    ) -> StageResult:
        """Stage 1: Static graph prefilter.

        Fast analysis that rejects candidates that are clearly invalid
        based on structural constraints (no inference required).

        Args:
            candidates: Input candidates.

        Returns:
            StageResult with filtered candidates.
        """
        logger.info(f"Stage 1: Prefiltering {len(candidates)} candidates")

        valid = []
        rejected = []

        for cand in candidates:
            config = cand.config

            # Check structural constraints
            valid_candidate = True

            # head_type must be valid
            if config.get("head_type") not in ["cnn1d", "dscnn", "identity"]:
                valid_candidate = False

            # head_channels must be positive
            if config.get("head_channels", 0) <= 0:
                valid_candidate = False

            # Backbone depth must be in valid range
            if config.get("backbone_depth", 0) < 1:
                valid_candidate = False

            if valid_candidate:
                valid.append(cand)
            else:
                rejected.append(cand)

        logger.info(f"Stage 1: {len(valid)} valid, {len(rejected)} rejected")

        return StageResult(
            stage=SearchStage.STAGE1_PREFILTER,
            candidates_in=candidates,
            candidates_out=valid,
            metrics={
                "total_input": len(candidates),
                "total_output": len(valid),
                "rejected": len(rejected),
            },
        )

    def _classify_memory_state(
        self,
        cand: Candidate,
        fit_result: Dict[str, Any],
    ) -> ModelState:
        """Classify candidate into memory state based on peak memory.

        Args:
            cand: Candidate to classify.
            fit_result: Memory fit check result.

        Returns:
            ModelState classification.
        """
        peak_kb = fit_result.get("dram_usage_kb", 0)

        if peak_kb < self.BOARD_PRIORITY_THRESHOLD_KB:
            return ModelState.BOARD_PRIORITY_BASELINE
        elif peak_kb < self.MEMORY_BLOCK_THRESHOLD_KB:
            return ModelState.MEMORY_PASS
        else:
            return ModelState.MEMORY_BLOCKED

    def stage2_surrogate(
        self,
        candidates: List[Candidate],
    ) -> StageResult:
        """Stage 2: Surrogate cost model evaluation.

        Estimates peak memory and FLOPs without running the model.
        Filters candidates that don't fit in memory budget.
        Classifies candidates into memory states for downstream decisions.

        Args:
            candidates: Input candidates from Stage 1.

        Returns:
            StageResult with candidates that fit memory budget.
        """
        logger.info(f"Stage 2: Surrogate evaluation of {len(candidates)} candidates")

        fitting = []
        not_fitting = []
        memory_blocked = []

        for cand in candidates:
            config = cand.config

            # Estimate sizes
            params = estimate_role_head_params(
                RoleHeadConfig.from_dict(config)
            )
            flash = estimate_flash_size(
                RoleHeadConfig.from_dict(config)
            )

            # Check budget
            fit_result = self.budget.check_fit(config, params, flash)
            cand.objectives["memory_kb"] = fit_result["dram_usage_kb"]
            cand.objectives["flash_kb"] = fit_result["flash_usage_kb"]

            # Classify memory state
            memory_state = self._classify_memory_state(cand, fit_result)
            cand.state = memory_state

            if fit_result["fits"]:
                fitting.append(cand)
            else:
                not_fitting.append(cand)
                # Apply blocker penalty: memory_blocked models get -inf accuracy
                # for scoring purposes (they cannot proceed to board testing)
                if memory_state == ModelState.MEMORY_BLOCKED:
                    memory_blocked.append(cand)

        # Sort by memory efficiency and keep top K
        fitting.sort(key=lambda c: c.objectives.get("memory_kb", float('inf')))
        top_k = fitting[:self.stage2_top_k]

        logger.info(
            f"Stage 2: {len(fitting)} fit budget, {len(not_fitting)} don't fit. "
            f"Keeping top {len(top_k)}. {len(memory_blocked)} memory_blocked."
        )

        return StageResult(
            stage=SearchStage.STAGE2_SURROGATE,
            candidates_in=candidates,
            candidates_out=top_k,
            metrics={
                "total_input": len(candidates),
                "fit_budget": len(fitting),
                "exceed_budget": len(not_fitting),
                "memory_blocked": len(memory_blocked),
                "total_output": len(top_k),
            },
        )

    def stage3_server_train(
        self,
        candidates: List[Candidate],
        train_fn: Optional[Callable] = None,
    ) -> StageResult:
        """Stage 3: Server-side training for accuracy/F1 estimation.

        Trains the top-K candidates from Stage 2 on server hardware
        to estimate accuracy and F1 metrics.

        Args:
            candidates: Input candidates from Stage 2.
            train_fn: Optional training function. If None, uses surrogate.

        Returns:
            StageResult with candidates augmented with accuracy estimates.
        """
        logger.info(f"Stage 3: Server training of {len(candidates)} candidates")

        if train_fn is None and self.stage3_train_fn is None:
            # Use surrogate accuracy estimation
            logger.warning("No training function provided, using surrogate accuracy")
            for cand in candidates:
                # Memory-blocked models get a blocker penalty: -infinity accuracy
                # so they cannot be selected for board testing
                if cand.state == ModelState.MEMORY_BLOCKED:
                    cand.objectives["accuracy"] = float('-inf')
                    cand.objectives["f1_score"] = float('-inf')
                    continue

                # Surrogate accuracy based on model complexity
                # Larger models tend to have higher accuracy potential
                head_channels = cand.config.get("head_channels", 16)
                backbone_channels = cand.config.get("backbone_channels", 32)

                # Base accuracy + complexity bonus
                base_acc = 0.70
                complexity_bonus = min(0.15, (head_channels + backbone_channels) / 512)
                cand.objectives["accuracy"] = base_acc + complexity_bonus
                cand.objectives["f1_score"] = base_acc + complexity_bonus - 0.02

            return StageResult(
                stage=SearchStage.STAGE3_SERVER_TRAIN,
                candidates_in=candidates,
                candidates_out=candidates,
                metrics={"method": "surrogate", "total_input": len(candidates)},
            )

        # Use provided training function
        train_fn = train_fn or self.stage3_train_fn
        trained = train_fn(candidates)

        # Sort by accuracy and keep top K
        trained.sort(key=lambda c: c.objectives.get("accuracy", 0), reverse=True)
        top_k = trained[:self.stage3_top_k]

        logger.info(f"Stage 3: Keeping top {len(top_k)} after server training")

        return StageResult(
            stage=SearchStage.STAGE3_SERVER_TRAIN,
            candidates_in=candidates,
            candidates_out=top_k,
            metrics={
                "total_input": len(candidates),
                "total_output": len(top_k),
            },
        )

    def stage4_board_calibrate(
        self,
        candidates: List[Candidate],
        calibrate_fn: Optional[Callable] = None,
    ) -> StageResult:
        """Stage 4: Board calibration on real ESP32-S3 hardware.

        Runs the top-K candidates on actual ESP32-S3 hardware to measure
        real-world latency, memory usage, and accuracy.

        Prioritizes board_priority_baseline candidates (peak < 16KB) for
        immediate testing, then memory_pass candidates (peak < 128KB).

        Args:
            candidates: Input candidates from Stage 3.
            calibrate_fn: Optional calibration function. If None, uses surrogate.

        Returns:
            StageResult with candidates augmented with real measurements.
        """
        logger.info(f"Stage 4: Board calibration of {len(candidates)} candidates")

        # Select candidates for board testing using memory-safe priority
        board_candidates = self.selector.select_board_candidates(candidates, k=self.stage4_top_k)

        if calibrate_fn is None and self.stage4_calibrate_fn is None:
            # Use surrogate calibration (real hardware not available)
            logger.warning("No calibration function provided, using surrogate latency")

            for i, cand in enumerate(board_candidates):
                # Surrogate latency based on model size
                memory_kb = cand.objectives.get("memory_kb", 50)
                base_latency = 5.0  # ms
                cand.objectives["latency_ms"] = base_latency + memory_kb * 0.1
                cand.objectives["measured_accuracy"] = cand.objectives.get("accuracy", 0.75)

            return StageResult(
                stage=SearchStage.STAGE4_BOARD_CALIBRATE,
                candidates_in=candidates,
                candidates_out=board_candidates,
                metrics={
                    "method": "surrogate",
                    "board": "ESP32-S3",
                    "total_input": len(candidates),
                    "board_candidates": len(board_candidates),
                },
            )

        # Use provided calibration function
        calibrate_fn = calibrate_fn or self.stage4_calibrate_fn
        calibrated = calibrate_fn(board_candidates)

        # Sort by latency and keep top K
        calibrated.sort(key=lambda c: c.objectives.get("latency_ms", float('inf')))
        top_k = calibrated[:self.stage4_top_k]

        logger.info(f"Stage 4: Keeping top {len(top_k)} after board calibration")

        return StageResult(
            stage=SearchStage.STAGE4_BOARD_CALIBRATE,
            candidates_in=candidates,
            candidates_out=top_k,
            metrics={
                "total_input": len(candidates),
                "total_output": len(top_k),
            },
        )

    def stage5_pareto(
        self,
        candidates: List[Candidate],
    ) -> StageResult:
        """Stage 5: Pareto selection across all objectives with memory-aware scoring.

        Selects the final Pareto-optimal candidates from Stage 4 using
        memory-aware scoring: accuracy + (128KB - peak_bytes)/128KB * memory_bonus

        Memory bonus: +0.1 for peak < 64KB, +0.05 for peak < 128KB

        Args:
            candidates: Input candidates from Stage 4.

        Returns:
            StageResult with Pareto-optimal candidates.
        """
        logger.info(f"Stage 5: Pareto selection from {len(candidates)} candidates")

        # Exclude memory-blocked models from final selection
        eligible = self.selector.exclude_blocked(candidates)

        # Compute memory-aware scores
        scored = []
        for cand in eligible:
            score = self.selector.score_with_memory_bonus(cand)
            scored.append((score, cand))

        scored.sort(key=lambda x: x[0], reverse=True)

        # Get top candidates for Pareto frontier
        top_candidates = [c for _, c in scored[:self.stage4_top_k * 2]]

        # Compute Pareto frontier from top candidates
        frontier = self.selector.pareto_frontier(top_candidates)

        logger.info(f"Stage 5: Found {len(frontier)} Pareto-optimal candidates")

        return StageResult(
            stage=SearchStage.STAGE5_PARETO,
            candidates_in=candidates,
            candidates_out=frontier,
            metrics={
                "total_input": len(candidates),
                "eligible": len(eligible),
                "memory_blocked": len(candidates) - len(eligible),
                "total_output": len(frontier),
            },
        )

    def run_staged_search(
        self,
        configs: List[Dict[str, Any]],
        run_stage3: bool = True,
        run_stage4: bool = True,
    ) -> Tuple[List[Candidate], List[StageResult]]:
        """Run the full staged search pipeline.

        Args:
            configs: List of model configurations to search.
            run_stage3: Whether to run Stage 3 (server training).
            run_stage4: Whether to run Stage 4 (board calibration).

        Returns:
            Tuple of (final_candidates, stage_results).
        """
        # Convert configs to candidates
        candidates = [
            Candidate(config=cfg, objectives={})
            for cfg in configs
        ]

        logger.info(f"Starting staged search with {len(candidates)} candidates")

        results = []

        # Stage 1: Static graph prefilter
        result1 = self.stage1_prefilter(candidates)
        results.append(result1)
        if not result1.candidates_out:
            logger.warning("Stage 1 filtered all candidates")
            return [], results
        candidates = result1.candidates_out

        # Stage 2: Surrogate cost model
        result2 = self.stage2_surrogate(candidates)
        results.append(result2)
        if not result2.candidates_out:
            logger.warning("Stage 2 filtered all candidates")
            return [], results
        candidates = result2.candidates_out

        # Stage 3: Server training
        if run_stage3:
            result3 = self.stage3_server_train(candidates)
            results.append(result3)
            if not result3.candidates_out:
                logger.warning("Stage 3 filtered all candidates")
                return [], results
            candidates = result3.candidates_out
        else:
            logger.info("Skipping Stage 3 (server training)")

        # Stage 4: Board calibration
        if run_stage4:
            result4 = self.stage4_board_calibrate(candidates)
            results.append(result4)
            if not result4.candidates_out:
                logger.warning("Stage 4 filtered all candidates")
                return [], results
            candidates = result4.candidates_out
        else:
            logger.info("Skipping Stage 4 (board calibration)")

        # Stage 5: Pareto selection
        result5 = self.stage5_pareto(candidates)
        results.append(result5)

        logger.info(f"Staged search complete: {len(result5.candidates_out)} final candidates")

        return result5.candidates_out, results


def run_staged_search(
    configs: List[Dict[str, Any]],
    budget: Optional[MemoryBudget] = None,
    stage3_train_fn: Optional[Callable] = None,
    stage4_calibrate_fn: Optional[Callable] = None,
    run_stage3: bool = True,
    run_stage4: bool = True,
) -> Tuple[List[Candidate], List[StageResult]]:
    """Convenience function to run staged search.

    Args:
        configs: List of model configurations to search.
        budget: Memory budget (default: ESP32-S3).
        stage3_train_fn: Optional server training function.
        stage4_calibrate_fn: Optional board calibration function.
        run_stage3: Whether to run Stage 3.
        run_stage4: Whether to run Stage 4.

    Returns:
        Tuple of (final_candidates, stage_results).
    """
    if budget is None:
        budget = MemoryBudget.esp32s3_default()

    search = StagedSearch(
        budget=budget,
        selector=ParetoSelector(),
        stage3_train_fn=stage3_train_fn,
        stage4_calibrate_fn=stage4_calibrate_fn,
    )

    return search.run_staged_search(configs, run_stage3, run_stage4)


if __name__ == "__main__":
    # Quick sanity check
    logging.basicConfig(level=logging.INFO)

    # Create search space
    space = RoleHeadSearchSpace()
    configs = [cfg.to_dict() for cfg in space.enumerate()]

    print(f"Total configurations: {len(configs)}")

    # Run staged search
    final_candidates, results = run_staged_search(configs)

    print(f"\nFinal Pareto-optimal candidates: {len(final_candidates)}")
    for cand in final_candidates:
        print(f"  {cand.model_id}: {cand.objectives}")

    print("\nStage summary:")
    for r in results:
        print(f"  {r.stage.value}: {r.metrics}")
