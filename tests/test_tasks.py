import numpy as np

from autorole.baselines.methods import (
    evaluate_baselines,
    gossip_consensus,
    graph_interpolation,
)
from autorole.data.types import SensorGraphData, SplitInfo
from autorole.metrics import binary_metrics
from autorole.tasks.event_detection import (
    centralized_spatial_event_score,
    event_detection_metrics,
    local_event_score,
)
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


def test_event_injection_uses_independent_reproducible_split_streams():
    data = _tiny_data()
    data.mask[2, 1, -1] = 0.0
    masked_value = float(data.x[2, 1, -1])
    data.split = SplitInfo(
        train=np.arange(0, 4),
        val=np.arange(4, 6),
        test=np.arange(6, 8),
    )

    first = inject_event_on_background(data, seed=23, split_independent=True)
    second = inject_event_on_background(data, seed=23, split_independent=True)

    np.testing.assert_array_equal(first.x, second.x)
    np.testing.assert_array_equal(first.labels["event"], second.labels["event"])
    assert float(first.x[2, 1, -1]) == masked_value
    contract = first.metadata["event_injection"]
    assert contract["schema"] == "autorole.event-injection.v2"
    assert contract["split_independent"] is True
    assert set(contract["seed_material"]) == {"train", "val", "test"}


def test_binary_metrics_include_dependency_free_auc_with_ties():
    metrics = binary_metrics([0.1, 0.4, 0.4, 0.9], [0, 0, 1, 1])

    assert metrics["auroc"] == 0.875
    assert np.isclose(metrics["auprc"], 5.0 / 6.0)


def test_local_event_score_does_not_read_other_nodes() -> None:
    first = np.asarray([[[1.0], [0.0], [0.0]]], dtype=np.float32)
    changed_neighbors = np.asarray([[[1.0], [20.0], [-10.0]]], dtype=np.float32)

    assert local_event_score(first)[0, 0] == local_event_score(changed_neighbors)[0, 0]
    assert centralized_spatial_event_score(first)[0, 0] != (
        centralized_spatial_event_score(changed_neighbors)[0, 0]
    )


def test_graph_baselines_follow_source_to_destination_edges() -> None:
    data = SensorGraphData(
        x=np.asarray([[[2.0], [9.0], [50.0]]], dtype=np.float32),
        mask=np.asarray([[[1.0], [0.0], [1.0]]], dtype=np.float32),
        timestamps=np.asarray([0]),
        node_ids=["source", "destination", "unrelated"],
        channel_names=["value"],
        edge_index=np.asarray([[0], [1]], dtype=np.int64),
    )

    assert graph_interpolation(data)[0, 1, 0] == 2.0
    consensus = gossip_consensus(np.asarray([[2.0, 10.0, 50.0]]), data, rounds=1)
    np.testing.assert_allclose(consensus, [[2.0, 6.0, 50.0]])


def test_reconstruction_baselines_score_only_held_out_values():
    results = evaluate_baselines(_tiny_data(), task="masked_reconstruction")

    assert results["local_only"]["mae"] > 0.0
    assert results["graph_interpolation"]["rmse"] > 0.0
