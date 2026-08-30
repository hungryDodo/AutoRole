import numpy as np
import pytest

from autorole.train.multidataset_batch import (
    MultiDatasetBatch,
    TemporalTaskBatch,
)


def _microbatch(
    dataset_id: str,
    task: str,
    *,
    channels: int,
    target_shape: tuple[int, ...] | None = None,
) -> TemporalTaskBatch:
    inputs = np.arange(2 * 3 * 2 * channels, dtype=np.float32).reshape(
        2, 3, 2, channels
    )
    targets = np.zeros(target_shape or inputs.shape, dtype=np.float32)
    reset_mask = np.zeros((2, 3), dtype=bool)
    reset_mask[:, 0] = True
    return TemporalTaskBatch(
        dataset_id=dataset_id,
        task=task,
        inputs=inputs,
        input_mask=np.ones_like(inputs),
        targets=targets,
        target_mask=np.ones_like(targets, dtype=np.float32),
        reset_mask=reset_mask,
        metadata={"normalization": "train_only_dataset_specific"},
    )


def test_batch_keeps_heterogeneous_dataset_shapes_in_separate_microbatches() -> None:
    batch = MultiDatasetBatch(
        (
            _microbatch(
                "opportunity", "masked_reconstruction", channels=13
            ),
            _microbatch("intel_lab", "next_window_forecast", channels=4),
            _microbatch(
                "wesad", "stress_classification", channels=8, target_shape=(2, 3)
            ),
        )
    )

    assert batch.dataset_ids == ("opportunity", "intel_lab", "wesad")
    assert [item.inputs.shape[-1] for item in batch.microbatches] == [13, 4, 8]
    assert batch.normalized_loss_weights() == pytest.approx(
        {
            "opportunity/masked_reconstruction": 1 / 3,
            "intel_lab/next_window_forecast": 1 / 3,
            "wesad/stress_classification": 1 / 3,
        }
    )


def test_default_weighting_balances_datasets_before_tasks() -> None:
    batch = MultiDatasetBatch(
        (
            _microbatch(
                "opportunity", "masked_reconstruction", channels=13
            ),
            _microbatch(
                "opportunity", "next_window_forecast", channels=13
            ),
            _microbatch("intel_lab", "masked_reconstruction", channels=4),
        )
    )
    assert batch.normalized_loss_weights() == pytest.approx(
        {
            "opportunity/masked_reconstruction": 0.25,
            "opportunity/next_window_forecast": 0.25,
            "intel_lab/masked_reconstruction": 0.5,
        }
    )


def test_explicit_dataset_and_task_weights_are_normalized() -> None:
    batch = MultiDatasetBatch(
        (
            _microbatch("pamap2", "activity_classification", channels=10),
            _microbatch("metropt3", "anomaly_detection", channels=15),
        )
    )
    assert batch.normalized_loss_weights(
        dataset_weights={"pamap2": 2.0, "metropt3": 1.0},
        task_weights={"activity_classification": 0.5, "anomaly_detection": 2.0},
    ) == pytest.approx(
        {
            "pamap2/activity_classification": 1 / 3,
            "metropt3/anomaly_detection": 2 / 3,
        }
    )


def test_microbatch_validates_masks_reset_and_registered_task() -> None:
    valid = _microbatch("intel_lab", "masked_reconstruction", channels=4)

    bad_input_mask = valid.input_mask.copy()
    bad_input_mask[0, 0, 0, 0] = 0.25
    with pytest.raises(ValueError, match="input_mask.*binary"):
        TemporalTaskBatch(
            **{**valid.as_kwargs(), "input_mask": bad_input_mask}
        )

    bad_reset = valid.reset_mask.copy()
    bad_reset[0, 0] = False
    with pytest.raises(ValueError, match="first step.*reset"):
        TemporalTaskBatch(**{**valid.as_kwargs(), "reset_mask": bad_reset})

    with pytest.raises(ValueError, match="unsupported task"):
        TemporalTaskBatch(**{**valid.as_kwargs(), "task": "future_label_leak"})


def test_batch_rejects_duplicate_loss_keys_and_bad_weights() -> None:
    item = _microbatch("intel_lab", "masked_reconstruction", channels=4)
    with pytest.raises(ValueError, match="duplicate dataset/task"):
        MultiDatasetBatch((item, item))
    with pytest.raises(ValueError, match="non-negative finite"):
        MultiDatasetBatch((item,)).normalized_loss_weights(
            dataset_weights={"intel_lab": -1.0}
        )


def test_microbatch_converts_to_torch_without_changing_target_dtype() -> None:
    item = _microbatch(
        "wesad", "stress_classification", channels=8, target_shape=(2, 3)
    )
    classification = TemporalTaskBatch(
        **{**item.as_kwargs(), "targets": item.targets.astype(np.int64)}
    )
    tensors = classification.to_torch(device="cpu")
    assert tuple(tensors["inputs"].shape) == (2, 3, 2, 8)
    assert str(tensors["targets"].dtype) == "torch.int64"
    assert str(tensors["reset_mask"].dtype) == "torch.bool"
