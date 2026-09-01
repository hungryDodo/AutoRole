import numpy as np
import pytest

from autorole.metrics import binary_metrics
from autorole.train.evaluation import (
    _classification_metrics,
    _selected_indices,
    select_f1_threshold,
)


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
    assert policy == "class_balanced_contiguous_causal_window"
    assert np.all(np.diff(selected) == 1)
    assert np.count_nonzero(target[selected, 0] == 0) == 5
    assert np.count_nonzero(target[selected, 0] == 1) == 5


def test_binary_evaluation_rejects_a_one_class_source_split() -> None:
    with pytest.raises(ValueError, match="positive and negative"):
        _selected_indices(
            np.arange(8, dtype=np.int64),
            4,
            np.ones((8, 2), dtype=np.int64),
        )


def test_inactive_task_rows_are_abstentions_not_zero_logit_predictions() -> None:
    logits = np.asarray(
        [[[-4.0, 4.0], [4.0, -4.0], [0.0, 0.0], [0.0, 0.0]]],
        dtype=np.float32,
    )
    target = np.asarray([[1, 0, 1, 0]], dtype=np.int64)
    active = np.asarray([[True, True, False, False]])

    metrics = _classification_metrics(
        logits, target, None, active, abstain_penalty=0.75
    )

    assert metrics["task_coverage"] == 0.5
    assert metrics["task_abstained_elements"] == 2
    assert metrics["selective_auprc"] == 1.0
    assert metrics["auprc"] == 0.5
    assert metrics["loss"] >= 0.375
