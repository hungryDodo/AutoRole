import json
from pathlib import Path

import numpy as np
import pytest

from autorole.metrics import binary_metrics
from autorole.train.evaluation import (
    EVALUATION_PROTOCOL,
    _classification_metrics,
    _selected_indices,
    select_f1_threshold,
)
from autorole.train.checkpoints import sha256_file
from autorole.train.evaluation_summary import summarize_cross_validation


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


def test_cross_validation_summary_binds_causal_evaluations(tmp_path: Path) -> None:
    for fold, auprc in enumerate((0.4, 0.8)):
        stage_dir = tmp_path / f"experiment_fold_{fold}" / "qat" / "seed_7"
        stage_dir.mkdir(parents=True)
        split_metrics = {
            "evaluation_protocol": EVALUATION_PROTOCOL,
            "auprc": auprc,
            "auroc": auprc + 0.1,
            "calibrated_f1": auprc + 0.05,
            "loss": 1.0 - auprc,
            "task_coverage": 1.0,
            "steps": 8,
            "selection_policy": "class_balanced_contiguous_causal_window",
        }
        evaluation = {
            split: dict(split_metrics) for split in ("train", "val", "test")
        }
        evaluation_path = stage_dir / "evaluation.json"
        evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
        (stage_dir / "run_manifest.json").write_text(
            json.dumps(
                {
                    "evaluation_protocol": EVALUATION_PROTOCOL,
                    "evaluation_sha256": sha256_file(evaluation_path),
                    "checkpoint_sha256": str(fold) * 64,
                }
            ),
            encoding="utf-8",
        )

    summary = summarize_cross_validation(
        tmp_path,
        run_prefix="experiment",
        folds=(0, 1),
        stages=("qat",),
        seed=7,
    )
    assert summary["summaries"]["qat"]["aggregate"]["auprc"]["mean"] == pytest.approx(
        0.6
    )
