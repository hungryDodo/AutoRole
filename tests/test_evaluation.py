import numpy as np
import pytest

from autorole.metrics import binary_metrics
from autorole.train.evaluation import _selected_indices, select_f1_threshold


def test_validation_threshold_recovers_shifted_binary_scores() -> None:
    probability = np.asarray([0.05, 0.10, 0.20, 0.25], dtype=np.float32)
    target = np.asarray([0, 0, 1, 1], dtype=np.int64)

    threshold = select_f1_threshold(probability, target)
    metrics = binary_metrics(probability, target, threshold=threshold)

    assert threshold == probability[2]
    assert metrics["f1"] == 1.0


def test_truncated_binary_evaluation_retains_equal_time_class_support() -> None:
    indices = np.arange(30, dtype=np.int64)
    target = np.repeat(
        np.asarray([0] * 15 + [1] * 15, dtype=np.int64)[:, None], 4, axis=1
    )

    selected, truncated, policy = _selected_indices(indices, 10, target)

    assert truncated is True
    assert policy == "binary_support_stratified_time"
    assert np.count_nonzero(target[selected, 0] == 0) == 5
    assert np.count_nonzero(target[selected, 0] == 1) == 5


def test_binary_evaluation_rejects_a_one_class_source_split() -> None:
    with pytest.raises(ValueError, match="positive and negative"):
        _selected_indices(
            np.arange(8, dtype=np.int64),
            4,
            np.ones((8, 2), dtype=np.int64),
        )
