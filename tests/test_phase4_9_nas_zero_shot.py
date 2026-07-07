"""Tests for Phase 4.9 NAS Zero-Shot search module."""

from __future__ import annotations

import pytest
import random

from swarm_sense.search.search_space import (
    ArchitectureConfig,
    SEARCH_SPACE,
    is_valid_config,
    count_possible_candidates,
    random_sample_config,
    sample_random_candidates,
)
from swarm_sense.search.zero_shot_proxy import (
    proxy_hardware,
    proxy_expressiveness,
    zero_shot_score,
    score_candidate,
    compare_to_baseline,
    ESP32_ARENA_LIMIT_BYTES,
)
from swarm_sense.search.candidate_generator import (
    sample_candidates,
    filter_candidates,
    score_and_rank_candidates,
    generate_search_results,
)


class TestSearchSpace:
    """Tests for search space definition."""

    def test_search_space_has_11_dimensions(self):
        """Verify search space has exactly 11 dimensions."""
        assert len(SEARCH_SPACE) == 11

    def test_architecture_families(self):
        """Verify architecture family options."""
        families = SEARCH_SPACE["architecture_family"]
        assert "CNN1D" in families
        assert "DSCNN" in families
        assert "TCN" in families
        assert "MLP" in families

    def test_channels_options(self):
        """Verify channel options are valid."""
        ch0 = SEARCH_SPACE["channels_block0"]
        ch1 = SEARCH_SPACE["channels_block1"]
        assert all(c in [4, 8, 16, 32] for c in ch0)
        assert all(c in [8, 16, 32, 64] for c in ch1)

    def test_kernel_sizes(self):
        """Verify kernel size options."""
        kernels = SEARCH_SPACE["kernel_size"]
        assert kernels == [5, 7, 9, 11]

    def test_count_possible_candidates(self):
        """Verify total search space size calculation."""
        # Expected: 4 * 3 * 4 * 4 * 4 * 3 * 2 * 2 * 3 * 3 * 3 = 248832
        total = count_possible_candidates()
        assert total == 4 * 3 * 4 * 4 * 4 * 3 * 2 * 2 * 3 * 3 * 3


class TestArchitectureConfig:
    """Tests for ArchitectureConfig dataclass."""

    def test_default_config(self):
        """Verify default configuration."""
        config = ArchitectureConfig()
        assert config.architecture_family == "CNN1D"
        assert config.num_blocks == 1
        assert config.channels_block0 == 16
        assert config.kernel_size == 7

    def test_to_dict_roundtrip(self):
        """Verify to_dict and from_dict work correctly."""
        config = ArchitectureConfig(
            architecture_family="DSCNN",
            num_blocks=2,
            channels_block0=8,
            channels_block1=16,
            kernel_size=9,
            stride_block0=2,
            pool_after_block0=True,
            depthwise_separable=True,
            tcn_dilation_pattern=[1, 2, 4],
            dropout_rate=0.1,
            normalization="layernorm",
        )
        d = config.to_dict()
        restored = ArchitectureConfig.from_dict(d)
        assert restored.architecture_family == config.architecture_family
        assert restored.num_blocks == config.num_blocks
        assert restored.tcn_dilation_pattern == [1, 2, 4]

    def test_hashable(self):
        """Verify configs can be hashed (for set/dict)."""
        config1 = ArchitectureConfig(architecture_family="CNN1D", num_blocks=1)
        config2 = ArchitectureConfig(architecture_family="CNN1D", num_blocks=1)
        config3 = ArchitectureConfig(architecture_family="DSCNN", num_blocks=1)
        assert hash(config1) == hash(config2)
        assert hash(config1) != hash(config3)


class TestHardConstraints:
    """Tests for hard constraint validation."""

    def test_tcn_dilation_length_must_match_blocks(self):
        """TCN dilation pattern length must match num_blocks."""
        # Valid: 3 blocks with 3 dilations
        config = ArchitectureConfig(
            architecture_family="TCN",
            num_blocks=3,
            tcn_dilation_pattern=[1, 2, 4],
        )
        valid, _ = is_valid_config(config)
        assert valid

        # Invalid: 2 blocks with 3 dilations
        config = ArchitectureConfig(
            architecture_family="TCN",
            num_blocks=2,
            tcn_dilation_pattern=[1, 2, 4],
        )
        valid, reason = is_valid_config(config)
        assert not valid
        assert "dilation" in reason.lower()

    def test_depthwise_only_for_cnn1d_dscnn(self):
        """Depthwise separable only valid for CNN1D/DSCNN."""
        config = ArchitectureConfig(
            architecture_family="MLP",
            depthwise_separable=True,
        )
        valid, reason = is_valid_config(config)
        assert not valid
        assert "depthwise" in reason.lower()

    def test_stride_and_pool_conflict(self):
        """Cannot have stride > 1 AND pool_after_block0=True."""
        config = ArchitectureConfig(
            stride_block0=2,
            pool_after_block0=True,
        )
        valid, reason = is_valid_config(config)
        assert not valid
        assert "stride" in reason.lower() or "pool" in reason.lower()


class TestRandomSampling:
    """Tests for random candidate sampling."""

    def test_sample_candidates_returns_correct_count(self):
        """Verify sampling returns requested number of candidates."""
        candidates = sample_candidates(num_samples=100, seed=42)
        assert len(candidates) == 100

    def test_all_sampled_are_valid(self):
        """Verify all sampled candidates pass hard constraints."""
        candidates = sample_candidates(num_samples=50, seed=42)
        for config in candidates:
            valid, reason = is_valid_config(config)
            assert valid, f"Invalid config: {reason}"

    def test_sampling_reproducibility(self):
        """Verify same seed produces same results."""
        c1 = sample_candidates(num_samples=20, seed=123)
        c2 = sample_candidates(num_samples=20, seed=123)
        assert len(c1) == len(c2)
        for a, b in zip(c1, c2):
            assert a.to_dict() == b.to_dict()


class TestHardwareProxy:
    """Tests for hardware proxy."""

    def test_memory_blocked_for_large_channels(self):
        """Very large channel counts should be memory blocked."""
        config = ArchitectureConfig(
            architecture_family="CNN1D",
            num_blocks=3,
            channels_block0=32,
            channels_block1=64,
            kernel_size=11,
            stride_block0=1,
        )
        hw = proxy_hardware(config)
        assert hw.memory_blocked == True
        assert hw.peak_kb > 80

    def test_small_config_not_blocked(self):
        """Small configurations should not be memory blocked."""
        config = ArchitectureConfig(
            architecture_family="CNN1D",
            num_blocks=1,
            channels_block0=4,
            channels_block1=8,
            kernel_size=5,
            stride_block0=2,
        )
        hw = proxy_hardware(config)
        assert hw.memory_blocked == False
        assert hw.peak_kb < 20

    def test_peak_kb_calculation(self):
        """Verify peak KB is calculated correctly."""
        config = ArchitectureConfig(
            architecture_family="CNN1D",
            num_blocks=1,
            channels_block0=8,
            channels_block1=16,
            kernel_size=7,
            stride_block0=1,
        )
        hw = proxy_hardware(config)
        assert hw.peak_kb > 0
        assert hw.peak_kb < 80  # Should not be blocked


class TestExpressivenessProxy:
    """Tests for expressiveness proxy."""

    def test_expressiveness_between_0_and_1(self):
        """Expressiveness scores should be normalized 0-1."""
        candidates = sample_candidates(num_samples=20, seed=42)
        for config in candidates:
            expr = proxy_expressiveness(config)
            assert 0 <= expr.combined_expressiveness <= 1
            assert 0 <= expr.kernel_channel_score <= 1
            assert 0 <= expr.linear_region_coverage <= 1

    def test_dscnn_has_higher_expressiveness(self):
        """DSCNN should have higher expressiveness multiplier than CNN1D."""
        cnn_config = ArchitectureConfig(architecture_family="CNN1D", num_blocks=2, channels_block0=16, channels_block1=32, kernel_size=7)
        dscnn_config = ArchitectureConfig(architecture_family="DSCNN", num_blocks=2, channels_block0=16, channels_block1=32, kernel_size=7)

        cnn_expr = proxy_expressiveness(cnn_config)
        dscnn_expr = proxy_expressiveness(dscnn_config)

        # DSCNN should have higher kernel_channel_score due to multiplier
        assert dscnn_expr.kernel_channel_score >= cnn_expr.kernel_channel_score


class TestZeroShotScore:
    """Tests for combined zero-shot score."""

    def test_blocked_candidates_score_zero(self):
        """Memory blocked candidates should get zero score."""
        config = ArchitectureConfig(
            architecture_family="CNN1D",
            num_blocks=3,
            channels_block0=32,
            channels_block1=64,
            kernel_size=11,
        )
        result = zero_shot_score(config)
        assert result.memory_blocked == True
        assert result.zero_shot_score == 0.0

    def test_feasible_candidates_score_nonzero(self):
        """Non-blocked candidates should get positive score."""
        config = ArchitectureConfig(
            architecture_family="CNN1D",
            num_blocks=1,
            channels_block0=4,
            channels_block1=8,
            kernel_size=5,
            stride_block0=2,
        )
        result = zero_shot_score(config)
        assert result.memory_blocked == False
        assert result.zero_shot_score > 0

    def test_score_candidate_returns_tuple(self):
        """score_candidate should return (score, blocked, details)."""
        config = ArchitectureConfig()
        score, blocked, details = score_candidate(config)
        assert isinstance(score, float)
        assert isinstance(blocked, bool)
        assert isinstance(details, dict)
        assert "peak_kb" in details
        assert "expressiveness" in details


class TestCandidateGenerator:
    """Tests for candidate generation and filtering."""

    def test_filter_candidates_by_blocked(self):
        """filter_candidates should separate blocked from non-blocked."""
        candidates = sample_candidates(num_samples=50, seed=42)
        feasible = filter_candidates(candidates, blocked=False)
        blocked = filter_candidates(candidates, blocked=True)

        # All feasible should not be blocked
        for config in feasible:
            _, blocked_flag, _ = score_candidate(config)
            assert blocked_flag == False

        # All blocked should be blocked
        for config in blocked:
            _, blocked_flag, _ = score_candidate(config)
            assert blocked_flag == True

    def test_score_and_rank_returns_sorted(self):
        """Scored candidates should be sorted by score descending."""
        candidates = sample_candidates(num_samples=20, seed=42)
        ranked = score_and_rank_candidates(candidates)

        # Verify sorted
        scores = [score for _, score, _ in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_generate_search_results_structure(self):
        """Verify generate_search_results returns expected structure."""
        results = generate_search_results(num_samples=50, seed=42)

        assert "sampled_count" in results
        assert "memory_blocked_count" in results
        assert "feasible_count" in results
        assert "family_distribution" in results
        assert "top_10_candidates" in results
        assert "top_50_candidates" in results
        assert "any_beats_baseline" in results

        assert results["sampled_count"] == 50
        assert len(results["top_10_candidates"]) == 10


class TestBaselineComparison:
    """Tests for baseline comparison functionality."""

    def test_compare_to_baseline_returns_dict(self):
        """compare_to_baseline should return comparison metrics."""
        config = ArchitectureConfig()
        comparison = compare_to_baseline(config)

        assert "baseline_score" in comparison
        assert "candidate_score" in comparison
        assert "beats_baseline" in comparison
        assert "improvement_ratio" in comparison

    def test_some_candidates_beat_baseline(self):
        """At least some sampled candidates should beat baseline."""
        candidates = sample_candidates(num_samples=100, seed=42)
        beats_count = 0
        for config in candidates:
            comparison = compare_to_baseline(config)
            if comparison["beats_baseline"]:
                beats_count += 1

        assert beats_count > 0, "No candidates beat baseline - this seems wrong"


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_full_pipeline_1000_candidates(self):
        """Test full pipeline with 1000 candidates."""
        results = generate_search_results(num_samples=1000, seed=42)

        assert results["sampled_count"] == 1000
        assert results["memory_blocked_count"] + results["feasible_count"] == 1000
        assert len(results["top_10_candidates"]) == 10
        assert len(results["top_50_candidates"]) == 50

    def test_top_candidates_all_feasible(self):
        """Top 50 candidates should all be memory feasible."""
        results = generate_search_results(num_samples=100, seed=42)

        for item in results["top_50_candidates"]:
            assert item["details"]["memory_blocked"] == False
