from __future__ import annotations

import pytest
import torch

from autorole.train.checkpoint_selection import ValidationStateSelector


def _linear_with_weight(value: float) -> torch.nn.Linear:
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(value)
    return model


def test_best_validation_selector_restores_earliest_maximum() -> None:
    model = _linear_with_weight(1.0)
    selector = ValidationStateSelector.create("best_val", "classification")

    assert selector.consider(model, 0, 0.7)
    with torch.no_grad():
        model.weight.fill_(2.0)
    assert selector.consider(model, 1, 0.9)
    with torch.no_grad():
        model.weight.fill_(3.0)
    assert not selector.consider(model, 2, 0.9)

    selector.restore(model)
    assert model.weight.item() == pytest.approx(2.0)
    assert selector.metadata(2) == {
        "protocol": "best_val",
        "metric": "auprc",
        "direction": "max",
        "selected_epoch": 1,
        "selected_value": 0.9,
    }


def test_regression_selector_minimizes_and_final_selection_is_noop() -> None:
    model = _linear_with_weight(1.0)
    selector = ValidationStateSelector.create("best_val", "regression")
    selector.consider(model, 0, 0.5)
    with torch.no_grad():
        model.weight.fill_(2.0)
    selector.consider(model, 1, 0.2)
    selector.restore(model)
    assert model.weight.item() == pytest.approx(2.0)
    assert selector.metric == "mae"
    assert selector.direction == "min"

    final = ValidationStateSelector.create("final", "classification")
    assert not final.consider(model, 0, 1.0)
    final.restore(model)
    assert final.metadata(3)["selected_epoch"] == 3


def test_checkpoint_selector_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="checkpoint selection"):
        ValidationStateSelector.create("unknown", "classification")
    with pytest.raises(ValueError, match="task mode"):
        ValidationStateSelector.create("best_val", "ranking")
    selector = ValidationStateSelector.create("best_val", "classification")
    with pytest.raises(ValueError, match="finite"):
        selector.consider(_linear_with_weight(1.0), 0, float("nan"))
