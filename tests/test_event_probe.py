from __future__ import annotations

import numpy as np
import pytest

from autorole.data.event_probe import audit_event_feature_invariance
from autorole.data.types import SensorGraphData, SplitInfo


def _data() -> SensorGraphData:
    x = np.asarray(
        [
            [[0.0, 0.0], [0.1, 1.0], [0.2, 2.0]],
            [[1.0, 0.0], [0.2, 1.0], [0.3, 2.0]],
            [[0.1, 0.0], [1.2, 1.0], [0.4, 2.0]],
            [[0.2, 0.0], [0.3, 1.0], [1.4, 2.0]],
            [[1.1, 0.0], [0.4, 1.0], [0.5, 2.0]],
            [[0.3, 0.0], [1.3, 1.0], [0.6, 2.0]],
        ],
        dtype=np.float32,
    )
    mask = np.ones_like(x)
    mask[4, 2, 0] = 0.0
    labels = (x[..., 0] > 0.9).astype(np.float32)
    return SensorGraphData(
        x=x,
        mask=mask,
        timestamps=np.arange(6),
        node_ids=["0", "1", "2"],
        channel_names=["signal", "control"],
        edge_index=np.asarray([[0, 1], [1, 2]], dtype=np.int64),
        labels={"event": labels},
        metadata={
            "event_injection": {"channel": 0, "seed": 23},
            "sequence_reset_indices": [0, 4],
        },
        split=SplitInfo(
            train=np.arange(4, dtype=np.int64),
            val=np.arange(4, 6, dtype=np.int64),
            test=np.asarray([], dtype=np.int64),
        ),
    )


def test_event_probe_is_train_validation_only_and_tracks_information_scope() -> None:
    report = audit_event_feature_invariance(_data(), ema_alphas=(0.1,))

    assert report["split_scope"] == ["train", "val"]
    assert report["held_out_test_consulted"] is False
    assert report["event_channel_name"] == "signal"
    assert report["candidates"]["local_absolute"]["information_scope"] == "local_current"
    assert report["candidates"]["one_hop_mean"]["information_scope"] == "one_hop_current"
    assert report["candidates"]["centralized_all_node_residual"][
        "information_scope"
    ] == "centralized_current_oracle"
    assert set(report["candidates"]["local_absolute"]) == {
        "information_scope",
        "train",
        "val",
    }


def test_event_probe_requires_channel_provenance_and_valid_ema() -> None:
    data = _data()
    data.metadata.pop("event_injection")
    assert audit_event_feature_invariance(data, channel=-2)["event_channel"] == 0

    with pytest.raises(ValueError, match="provenance"):
        audit_event_feature_invariance(data)
    with pytest.raises(ValueError, match="EMA"):
        audit_event_feature_invariance(data, channel=0, ema_alphas=(0.0,))
