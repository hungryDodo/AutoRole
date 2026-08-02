from __future__ import annotations

import pytest

from autorole.data.split_audit import audit_sensor_graph_splits
from replay_test_support import binary_segment_data


def test_split_audit_defaults_to_train_validation_and_reports_drift() -> None:
    report = audit_sensor_graph_splits(binary_segment_data())

    assert report["schema"] == "autorole.processed-split-audit.v1"
    assert [row["split"] for row in report["splits"]] == ["train", "val"]
    assert report["splits"][0]["event"]["positive_rate"] == 0.5
    assert report["splits"][1]["event"]["positive_rate"] == 0.5
    drift = report["drift_from_first_split"][0]
    assert drift["group_overlap"] == []
    assert len(drift["channels"]) == 2
    assert drift["standardized_mean_shift_max"] >= 0


def test_split_audit_opens_test_only_when_explicitly_requested() -> None:
    report = audit_sensor_graph_splits(binary_segment_data(), ("train", "test"))
    assert [row["split"] for row in report["splits"]] == ["train", "test"]

    with pytest.raises(ValueError, match="unique"):
        audit_sensor_graph_splits(binary_segment_data(), ("train", "train"))
    with pytest.raises(ValueError, match="unknown"):
        audit_sensor_graph_splits(binary_segment_data(), ("train", "future"))
