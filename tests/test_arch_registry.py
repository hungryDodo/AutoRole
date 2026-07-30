from __future__ import annotations

import torch

from autorole.models.nas import filter_by_budget, search_space, select_candidates
from autorole.models.registry import ArchitectureSpec, BlockSpec, DEFAULT_BLOCKS, parameter_count


def test_registry_instantiates_linear_mlp_conv_depthwise_recurrent_and_heads():
    assert set(DEFAULT_BLOCKS.names()) >= {
        "linear",
        "mlp",
        "conv1d",
        "depthwise_conv1d",
        "recurrent",
        "aggregation",
        "multi_head",
    }

    linear = DEFAULT_BLOCKS.build(BlockSpec("linear", 8, 4))
    mlp_residual = DEFAULT_BLOCKS.build(
        BlockSpec("mlp", 8, 8, hidden_dim=12, depth=2, residual=True)
    )
    assert linear(torch.zeros(2, 8)).shape == (2, 4)
    assert mlp_residual(torch.zeros(2, 8)).shape == (2, 8)

    for kind in ("conv1d", "depthwise_conv1d"):
        block = DEFAULT_BLOCKS.build(BlockSpec(kind, 4, 6, kernel_size=3))
        assert block(torch.zeros(2, 4, 9)).shape == (2, 6, 9)

    recurrent = DEFAULT_BLOCKS.build(BlockSpec("recurrent", 5, 7))
    assert recurrent(torch.zeros(3, 5), torch.zeros(3, 7)).shape == (3, 7)
    heads = DEFAULT_BLOCKS.build(BlockSpec("multi_head", 8, 3, heads=4))
    assert heads(torch.zeros(2, 8)).shape == (2, 4, 3)
    assert parameter_count([linear, recurrent, heads]) > 0


def test_aggregation_and_buffer_reuse_execution_metadata():
    aggregation = DEFAULT_BLOCKS.build(BlockSpec("aggregation", 4, 8))
    messages = torch.tensor([[[1.0, 3.0], [3.0, 1.0], [9.0, 9.0]]])
    valid = torch.tensor([[[1.0], [1.0], [0.0]]])
    torch.testing.assert_close(aggregation(messages, valid), torch.tensor([[2.0, 2.0, 3.0, 3.0]]))
    torch.testing.assert_close(
        aggregation(messages, torch.zeros_like(valid)), torch.zeros(1, 4)
    )

    architecture = ArchitectureSpec(
        blocks=(BlockSpec("mlp", 8, 8, residual=True),),
        buffer_reuse=True,
        execution="layerwise",
        communication_rounds=2,
    )
    assert architecture.buffer_reuse
    assert architecture.communication_rounds == 2


def test_seeded_random_search_and_largest_first_are_reproducible():
    candidates = filter_by_budget(search_space(), max_params=50_000)
    first = select_candidates(candidates, 12, "random", seed=31)
    second = select_candidates(candidates, 12, "random", seed=31)
    assert first == second
    largest = select_candidates(candidates, 12, "largest_first", seed=0)
    assert [candidate.approx_params for candidate in largest] == sorted(
        [candidate.approx_params for candidate in largest], reverse=True
    )


def test_search_budget_covers_compute_and_live_int8_buffers():
    roomy = filter_by_budget(
        search_space(), max_params=50_000, max_macs=100_000, max_activation_bytes=2_000
    )
    tight = filter_by_budget(
        search_space(), max_params=50_000, max_macs=20_000, max_activation_bytes=500
    )

    assert roomy
    assert tight
    assert len(tight) < len(roomy)
    assert all(candidate.approx_macs <= 20_000 for candidate in tight)
    assert all(candidate.approx_peak_activation_bytes <= 500 for candidate in tight)
