"""Tests for Phase 4.4-v3 Memory-Aware NAS (AutoRole).

This module tests:
- RoleHeadSearchSpace generates valid candidates
- StagedSearch stage outputs
- MemoryBudget.fit_check()
- ParetoSelector frontier computation
- Integration with existing Phase 4.3 search tests
"""

import pytest
from swarm_sense.search.role_head_search import (
    RoleHeadSearchSpace,
    RoleHeadConfig,
    estimate_role_head_params,
    estimate_flash_size,
    HEAD_TYPE,
    HEAD_CHANNELS,
)
from swarm_sense.search.memory_budget import (
    MemoryBudget,
    ESP32S3_DRAM,
    ESP32S3_FLASH_MODEL_MAX,
    check_model_fit,
)
from swarm_sense.search.pareto_selector import (
    ParetoSelector,
    Candidate,
    ObjectiveSpec,
    candidates_from_dicts,
    candidates_from_profiles,
)
from swarm_sense.search.staged_search import (
    StagedSearch,
    StageResult,
    SearchStage,
    run_staged_search,
)
from swarm_sense.search import (
    CNN1D_SPACE,
    DSCNN_SPACE,
    MLP_SPACE,
    generate_cnn1d_grid,
    generate_dscnn_grid,
    generate_mlp_grid,
)


class TestRoleHeadSearchSpace:
    """Tests for RoleHeadSearchSpace."""

    def test_search_space_enumerate(self):
        """Test that search space enumeration produces all expected candidates."""
        space = RoleHeadSearchSpace()
        candidates = space.enumerate()

        # 3 head_types × 3 head_channels = 9 candidates
        assert len(candidates) == 9
        assert len(space) == 9

    def test_search_space_default_values(self):
        """Test that default search space has correct fixed backbone."""
        space = RoleHeadSearchSpace()

        assert space.backbone_channels == 32
        assert space.backbone_depth == 3
        assert space.head_types == HEAD_TYPE
        assert space.head_channels == HEAD_CHANNELS

    def test_candidate_properties(self):
        """Test RoleHeadConfig properties."""
        config = RoleHeadConfig(
            backbone_channels=32,
            backbone_depth=3,
            head_type="cnn1d",
            head_channels=16,
        )

        assert config.model_id.startswith("rolehead_bc32_bd3_htcnn1d")
        assert "cnn1d" in config.model_id

    def test_candidate_serialization(self):
        """Test config to_dict and from_dict round-trip."""
        config = RoleHeadConfig(
            backbone_channels=16,
            backbone_depth=2,
            head_type="dscnn",
            head_channels=8,
        )

        d = config.to_dict()
        restored = RoleHeadConfig.from_dict(d)

        assert restored.backbone_channels == config.backbone_channels
        assert restored.backbone_depth == config.backbone_depth
        assert restored.head_type == config.head_type
        assert restored.head_channels == config.head_channels

    def test_estimate_params(self):
        """Test parameter estimation for different head types."""
        # CNN1D head
        cnn_config = RoleHeadConfig(head_type="cnn1d", head_channels=32)
        cnn_params = estimate_role_head_params(cnn_config)
        assert cnn_params > 0

        # DS-CNN head
        dscnn_config = RoleHeadConfig(head_type="dscnn", head_channels=32)
        dscnn_params = estimate_role_head_params(dscnn_config)
        assert dscnn_params > 0

        # Identity head (minimal params)
        id_config = RoleHeadConfig(head_type="identity", head_channels=16)
        id_params = estimate_role_head_params(id_config)
        assert id_params > 0  # Still has backbone params

    def test_estimate_flash_size(self):
        """Test flash size estimation."""
        config = RoleHeadConfig(head_type="cnn1d", head_channels=16, dtype="int8")
        flash = estimate_flash_size(config)
        assert flash > 0

        # int8 should be smaller than fp32
        config_fp32 = RoleHeadConfig(head_type="cnn1d", head_channels=16, dtype="fp32")
        flash_fp32 = estimate_flash_size(config_fp32)
        assert flash < flash_fp32


class TestMemoryBudget:
    """Tests for MemoryBudget."""

    def test_esp32s3_defaults(self):
        """Test ESP32-S3 default budget values."""
        budget = MemoryBudget.esp32s3_default()

        assert budget.dram_kb == 284.0
        assert budget.flash_model_kb == 1024.0

    def test_check_fit_passing(self):
        """Test budget check for a small model that fits."""
        budget = MemoryBudget.esp32s3_default()

        # A small model should fit
        config = {
            "model_id": "test_small",
            "head_type": "identity",
            "head_channels": 8,
        }
        # Small params and flash estimates
        result = budget.check_fit(config, estimated_params=50000, estimated_flash=100000)

        assert result["fits_dram"]
        assert result["fits_flash"]
        assert result["fits"]

    def test_check_fit_failing(self):
        """Test budget check for a large model that doesn't fit."""
        budget = MemoryBudget.esp32s3_default()

        config = {
            "model_id": "test_large",
            "head_type": "cnn1d",
            "head_channels": 32,
        }
        # Very large params (exceeds 284 KB DRAM)
        # Flash 2MB exceeds the 1MB budget
        result = budget.check_fit(config, estimated_params=500000, estimated_flash=2 * 1024 * 1024)

        assert not result["fits_dram"]
        assert not result["fits_flash"]
        assert not result["fits"]

    def test_can_fit(self):
        """Test quick can_fit method."""
        budget = MemoryBudget.esp32s3_default()

        small_config = {"model_id": "small"}
        assert budget.can_fit(small_config, 50000, 100000)

        large_config = {"model_id": "large"}
        assert not budget.can_fit(large_config, 500000, 2000000)

    def test_budget_utilization(self):
        """Test budget utilization calculation."""
        budget = MemoryBudget.esp32s3_default()

        util = budget.budget_utilization(estimated_params=102400, estimated_flash=204800)

        assert "dram_util_percent" in util
        assert "flash_util_percent" in util
        assert util["dram_util_percent"] > 0

    def test_relaxed_budget(self):
        """Test relaxed budget for server-side exploration."""
        budget = MemoryBudget.relaxed()

        assert budget.dram_kb > 8000  # Should be 8 GB
        assert budget.flash_model_kb > 10000  # Should be 10 GB


class TestParetoSelector:
    """Tests for ParetoSelector."""

    def test_dominates(self):
        """Test Pareto dominance check."""
        selector = ParetoSelector()

        cand_a = Candidate(
            config={"id": "A"},
            objectives={"accuracy": 0.9, "memory_kb": 100},
        )
        cand_b = Candidate(
            config={"id": "B"},
            objectives={"accuracy": 0.85, "memory_kb": 100},
        )
        cand_c = Candidate(
            config={"id": "C"},
            objectives={"accuracy": 0.9, "memory_kb": 150},
        )

        # A dominates B (better accuracy, same memory)
        assert selector.dominates(cand_a, cand_b)

        # A does dominate C (equal accuracy but strictly less memory)
        # cand_a: acc=0.9, mem=100 vs cand_c: acc=0.9, mem=150
        # cand_a is >= in all and < in memory, so it dominates
        assert selector.dominates(cand_a, cand_c)

        # B does not dominate A (worse accuracy)
        assert not selector.dominates(cand_b, cand_a)

    def test_pareto_frontier(self):
        """Test Pareto frontier computation."""
        selector = ParetoSelector()

        candidates = [
            Candidate(config={"id": "A"}, objectives={"accuracy": 0.9, "memory_kb": 100}),
            Candidate(config={"id": "B"}, objectives={"accuracy": 0.85, "memory_kb": 50}),
            Candidate(config={"id": "C"}, objectives={"accuracy": 0.92, "memory_kb": 150}),
            Candidate(config={"id": "D"}, objectives={"accuracy": 0.88, "memory_kb": 80}),
        ]

        frontier = selector.pareto_frontier(candidates)

        # Check that non-dominated candidates are returned
        frontier_ids = [c.config["id"] for c in frontier]
        assert "B" in frontier_ids  # Low memory, decent accuracy
        assert "C" in frontier_ids  # Highest accuracy

    def test_select_top_k(self):
        """Test top-K selection by weighted score."""
        selector = ParetoSelector()

        candidates = [
            Candidate(config={"id": "A"}, objectives={"accuracy": 0.9, "memory_kb": 100}),
            Candidate(config={"id": "B"}, objectives={"accuracy": 0.85, "memory_kb": 50}),
            Candidate(config={"id": "C"}, objectives={"accuracy": 0.92, "memory_kb": 150}),
        ]

        top2 = selector.select_top_k(candidates, k=2)

        assert len(top2) == 2

    def test_candidates_from_dicts(self):
        """Test creating candidates from config dicts."""
        configs = [
            {"model_id": "A", "head_type": "cnn1d"},
            {"model_id": "B", "head_type": "dscnn"},
        ]
        objectives = {"accuracy": 0.85, "memory_kb": 100}

        candidates = candidates_from_dicts(configs, objectives)

        assert len(candidates) == 2
        assert candidates[0].objectives["accuracy"] == 0.85
        assert candidates[1].model_id == "B"

    def test_candidates_from_profiles(self):
        """Test creating candidates from profile dicts."""
        profiles = [
            {"model_id": "A", "accuracy": 0.9, "memory_kb": 100},
            {"model_id": "B", "accuracy": 0.85, "memory_kb": 50},
        ]

        candidates = candidates_from_profiles(profiles)

        assert len(candidates) == 2
        assert candidates[0].objectives["accuracy"] == 0.9


class TestStagedSearch:
    """Tests for StagedSearch."""

    def test_stage1_prefilter(self):
        """Test Stage 1 static graph prefilter."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        candidates = [
            Candidate(config={"model_id": "valid", "head_type": "cnn1d", "head_channels": 16, "backbone_depth": 3}, objectives={}),
            Candidate(config={"model_id": "invalid_type", "head_type": "invalid", "head_channels": 16, "backbone_depth": 3}, objectives={}),
            Candidate(config={"model_id": "invalid_channels", "head_type": "cnn1d", "head_channels": -1, "backbone_depth": 3}, objectives={}),
        ]

        result = search.stage1_prefilter(candidates)

        assert len(result.candidates_out) == 1
        assert result.candidates_out[0].config["model_id"] == "valid"
        assert result.stage == SearchStage.STAGE1_PREFILTER

    def test_stage2_surrogate(self):
        """Test Stage 2 surrogate cost model."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        candidates = [
            Candidate(config={"model_id": "small", "head_type": "identity", "head_channels": 8, "backbone_channels": 32, "backbone_depth": 3}, objectives={}),
            Candidate(config={"model_id": "large", "head_type": "cnn1d", "head_channels": 32, "backbone_channels": 64, "backbone_depth": 4}, objectives={}),
        ]

        result = search.stage2_surrogate(candidates)

        # Both should be in output (surrogate doesn't reject based on size alone)
        assert len(result.candidates_out) >= 1
        assert "memory_kb" in result.candidates_out[0].objectives
        assert "flash_kb" in result.candidates_out[0].objectives

    def test_stage3_server_train(self):
        """Test Stage 3 server training (surrogate mode)."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        candidates = [
            Candidate(config={"model_id": "A", "head_channels": 16, "backbone_channels": 32}, objectives={}),
            Candidate(config={"model_id": "B", "head_channels": 32, "backbone_channels": 64}, objectives={}),
        ]

        result = search.stage3_server_train(candidates)

        assert len(result.candidates_out) == 2
        assert "accuracy" in result.candidates_out[0].objectives

    def test_stage4_board_calibrate(self):
        """Test Stage 4 board calibration (surrogate mode)."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        candidates = [
            Candidate(config={"model_id": "A", "head_channels": 16}, objectives={"memory_kb": 50}),
            Candidate(config={"model_id": "B", "head_channels": 32}, objectives={"memory_kb": 100}),
        ]

        result = search.stage4_board_calibrate(candidates)

        assert len(result.candidates_out) == 2
        assert "latency_ms" in result.candidates_out[0].objectives

    def test_stage5_pareto(self):
        """Test Stage 5 Pareto selection."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        candidates = [
            Candidate(config={"model_id": "A"}, objectives={"accuracy": 0.9, "memory_kb": 100, "latency_ms": 10}),
            Candidate(config={"model_id": "B"}, objectives={"accuracy": 0.85, "memory_kb": 50, "latency_ms": 5}),
            Candidate(config={"model_id": "C"}, objectives={"accuracy": 0.88, "memory_kb": 80, "latency_ms": 8}),
        ]

        result = search.stage5_pareto(candidates)

        assert len(result.candidates_out) >= 1
        assert result.stage == SearchStage.STAGE5_PARETO

    def test_run_staged_search(self):
        """Test full staged search pipeline."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        # Create small search space
        space = RoleHeadSearchSpace()
        configs = [cfg.to_dict() for cfg in space.enumerate()]

        final_candidates, results = search.run_staged_search(configs)

        # Should have results from all 5 stages
        assert len(results) == 5

        # Final candidates should be Pareto optimal
        assert len(final_candidates) >= 1

        # Each stage should have candidates in
        for r in results:
            assert len(r.candidates_in) > 0

    def test_run_staged_search_skip_stages(self):
        """Test staged search with stages skipped."""
        budget = MemoryBudget.esp32s3_default()
        selector = ParetoSelector()
        search = StagedSearch(budget=budget, selector=selector)

        space = RoleHeadSearchSpace()
        configs = [cfg.to_dict() for cfg in space.enumerate()]

        final_candidates, results = search.run_staged_search(
            configs, run_stage3=False, run_stage4=False
        )

        # Should have 3 stages (1, 2, 5) when 3 and 4 are skipped
        assert len(results) == 3


class TestPhase43Compatibility:
    """Tests to ensure Phase 4.3 search still works."""

    def test_cnn1d_space(self):
        """Test CNN1D search space."""
        assert "channels" in CNN1D_SPACE
        assert "kernel_size" in CNN1D_SPACE
        assert len(CNN1D_SPACE["channels"]) > 0

    def test_dscnn_space(self):
        """Test DS-CNN search space."""
        assert "pointwise_channels" in DSCNN_SPACE
        assert "depthwise_kernel" in DSCNN_SPACE
        assert len(DSCNN_SPACE["pointwise_channels"]) > 0

    def test_mlp_space(self):
        """Test MLP search space."""
        assert "hidden_size" in MLP_SPACE
        assert "layers" in MLP_SPACE
        assert len(MLP_SPACE["hidden_size"]) > 0

    def test_generate_cnn1d_grid(self):
        """Test CNN1D candidate generation."""
        candidates = generate_cnn1d_grid()
        assert len(candidates) > 0

    def test_generate_dscnn_grid(self):
        """Test DS-CNN candidate generation."""
        candidates = generate_dscnn_grid()
        assert len(candidates) > 0

    def test_generate_mlp_grid(self):
        """Test MLP candidate generation."""
        candidates = generate_mlp_grid()
        assert len(candidates) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
