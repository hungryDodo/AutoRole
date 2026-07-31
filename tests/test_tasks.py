import numpy as np

from autorole.baselines.methods import evaluate_baselines
from autorole.data.types import SensorGraphData
from autorole.metrics import binary_metrics
from autorole.tasks.event_detection import event_detection_metrics, local_event_score
from autorole.tasks.event_injection import inject_event_on_background
from autorole.tasks.localization import derived_localization_metrics
from autorole.tasks.masked_reconstruction import make_masked_reconstruction, reconstruction_metrics


def _tiny_data():
    x = np.random.default_rng(0).normal(size=(8, 4, 3)).astype(np.float32)
    return SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(8),
        node_ids=["0", "1", "2", "3"],
        channel_names=["a", "b", "c"],
        coords=np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
    )


def test_tasks_shape_and_metrics():
    data = _tiny_data()
    rec = make_masked_reconstruction(data, mask_ratio=0.3)
    assert rec["input"].shape == data.x.shape
    assert reconstruction_metrics(rec["input"], rec["target"], rec["target_mask"])["mae"] >= 0
    event = inject_event_on_background(data)
    score = local_event_score(event.x)
    assert event_detection_metrics(score, event.labels["event"])["accuracy"] >= 0
    assert derived_localization_metrics(score, event.coords, event.labels["event_center"])["weighted_centroid_rmse"] >= 0


def test_binary_metrics_include_dependency_free_auc_with_ties():
    metrics = binary_metrics([0.1, 0.4, 0.4, 0.9], [0, 0, 1, 1])

    assert metrics["auroc"] == 0.875
    assert np.isclose(metrics["auprc"], 5.0 / 6.0)


def test_reconstruction_baselines_score_only_held_out_values():
    results = evaluate_baselines(_tiny_data(), task="masked_reconstruction")

    assert results["local_only"]["mae"] > 0.0
    assert results["graph_interpolation"]["rmse"] > 0.0
