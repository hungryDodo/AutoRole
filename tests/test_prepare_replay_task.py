from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo, load_sensor_graph, save_sensor_graph


ROOT = Path(__file__).resolve().parents[1]


def _source(path: Path) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(18, 4, 2)).astype(np.float32)
    data = SensorGraphData(
        x=x,
        mask=np.ones_like(x),
        timestamps=np.arange(18),
        node_ids=["0", "1", "2", "3"],
        channel_names=["a", "b"],
        coords=np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
        edge_index=np.asarray([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=np.int64),
        metadata={
            "dataset": "fixture",
            "graph_provenance": "fixture_measured",
            "coordinate_provenance": "fixture_measured",
        },
        split=SplitInfo(
            train=np.arange(0, 10),
            val=np.arange(10, 14),
            test=np.arange(14, 18),
        ),
    )
    data.fit_normalization()
    save_sensor_graph(data, path)


def test_prepare_replay_task_dry_run_and_identity_reload(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "derived"
    _source(source)
    command = [
        sys.executable,
        str(ROOT / "scripts/sim/prepare_replay_task.py"),
        "--processed",
        str(source),
        "--out",
        str(output),
        "--seed",
        "23",
        "--sigma",
        "0.5",
    ]

    dry = subprocess.run([*command, "--dry-run"], check=True, capture_output=True, text=True)
    assert not output.exists()
    assert json.loads(dry.stdout)["split_policy"].startswith("independent_seed_stream")

    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    derived = load_sensor_graph(output)
    raw = load_sensor_graph(output, normalize=False)
    np.testing.assert_array_equal(derived.x, raw.x)
    assert 0.0 < payload["event_positive_rate"] < 1.0
    assert derived.metadata["paper_eligible"] is False
    assert derived.metadata["graph_provenance"] == "fixture_measured"
