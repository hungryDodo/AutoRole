from __future__ import annotations

import numpy as np
import pytest

from autorole.data.neighbor_holdout import audit_neighbor_signal_holdout
from autorole.data.types import SensorGraphData, SplitInfo


def _data() -> SensorGraphData:
    labels = np.repeat((np.arange(8) % 2)[:, None], 4, axis=1).astype(np.float32)
    x = np.zeros((8, 4, 2), dtype=np.float32)
    x[..., 0] = labels
    return SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(8),
        node_ids=["0", "1", "2", "3"],
        channel_names=["signal", "control"],
        edge_index=np.asarray(
            [[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64
        ),
        labels={"event": labels},
        metadata={"event_injection": {"channel": 0}},
        split=SplitInfo(
            train=np.asarray([], dtype=np.int64),
            val=np.arange(8, dtype=np.int64),
            test=np.asarray([], dtype=np.int64),
        ),
    )


def test_neighbor_holdout_proves_one_hop_value_without_test() -> None:
    report = audit_neighbor_signal_holdout(
        _data(), fractions=(0.5,), seeds=(7,), horizon=2
    )

    run = report["runs"][0]
    assert report["held_out_test_consulted"] is False
    assert report["event_channel_name"] == "signal"
    assert run["local_hidden_auprc"] == 0.5
    assert run["one_hop_auprc"] > run["local_hidden_auprc"]
    assert run["one_hop_auprc_gain"] == pytest.approx(
        run["one_hop_auprc"] - run["local_hidden_auprc"]
    )
    assert run["one_hop_normalized_auprc_gain"] == pytest.approx(
        run["one_hop_auprc_gain"] / (1.0 - run["local_hidden_auprc"])
    )
    assert run["one_hop_covered_auprc"] == 1.0
    assert 0.0 <= run["causal_one_hop_auprc"] <= 1.0
    assert run["causal_neighbor_coverage"] < run["neighbor_coverage"]
    assert run["held_node_exposure_min"] > 0


def test_neighbor_holdout_rejects_invalid_fraction_and_graph() -> None:
    data = _data()
    with pytest.raises(ValueError, match="fractions"):
        audit_neighbor_signal_holdout(data, fractions=(1.0,))

    data.edge_index = None
    with pytest.raises(ValueError, match="graph"):
        audit_neighbor_signal_holdout(data, fractions=(0.5,), seeds=(7,))


def test_neighbor_holdout_accepts_explicit_channel_without_event_provenance() -> None:
    data = _data()
    data.metadata = {}

    report = audit_neighbor_signal_holdout(
        data, fractions=(0.5,), seeds=(7,), horizon=2, channel=0
    )

    assert report["event_channel"] == 0
    with pytest.raises(ValueError, match="out of range"):
        audit_neighbor_signal_holdout(data, channel=9)
