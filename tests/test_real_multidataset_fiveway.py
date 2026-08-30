from __future__ import annotations

import pytest
import torch

from autorole.train.real_multidataset_fiveway import (
    FiveDatasetSharedHeavyPretrainer,
    summarize_five_dataset,
)
from autorole.train.real_multidataset_smoke import SharedBackbonePretrainer


CHANNELS = {
    "opportunity": 13,
    "intel_lab": 4,
    "metropt3": 15,
    "pamap2": 10,
    "uci_hydraulic": 1,
}


def test_fiveway_split_is_exact96_and_naive_at_initialization() -> None:
    torch.manual_seed(41)
    naive = SharedBackbonePretrainer(CHANNELS, 16)
    torch.manual_seed(41)
    conditional = FiveDatasetSharedHeavyPretrainer(CHANNELS, 16)
    inputs = torch.randn(2, 3, 6, 1)
    mask = torch.ones_like(inputs)
    reset = torch.tensor([[True, False, False], [True, False, False]])

    naive_outputs = naive("uci_hydraulic", inputs, mask, reset)
    conditional_outputs = conditional("uci_hydraulic", inputs, mask, reset)

    assert conditional.shared_vector_scales.numel() + 1 == 81
    assert sum(value.numel() for value in conditional.dataset_basis_scales.values()) == 15
    assert {value.numel() for value in conditional.dataset_basis_scales.values()} == {3}
    torch.testing.assert_close(conditional_outputs[0], naive_outputs[0], rtol=0, atol=0)
    torch.testing.assert_close(conditional_outputs[1], naive_outputs[1], rtol=0, atol=0)


def test_fiveway_model_rejects_incomplete_roster() -> None:
    with pytest.raises(ValueError, match="declared real datasets"):
        FiveDatasetSharedHeavyPretrainer(
            {name: value for name, value in CHANNELS.items() if name != "uci_hydraulic"}, 16
        )


def test_fiveway_summary_keeps_hydraulic_separate() -> None:
    row = {}
    for condition, base in (("single", 1.0), ("naive", 1.2), ("conditional", 0.9)):
        row[f"{condition}_validation"] = {
            name: {"combined": base + index * 0.1}
            for index, name in enumerate(CHANNELS)
        }

    result = summarize_five_dataset([row])

    assert set(result) == set(CHANNELS)
    assert result["uci_hydraulic"]["conditional_beats_naive_seeds"] == 1
    assert result["uci_hydraulic"]["conditional_beats_single_seeds"] == 1
