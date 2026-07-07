from pathlib import Path

import pytest

from autorole.data.indoor_fire import load_indoor_fire_dataset


def test_indoor_fire_loader_smoke():
    root = Path("/home/appuser/projects/datasets/indoor_fire")
    if not root.exists():
        pytest.skip("Indoor Fire data not available")
    data = load_indoor_fire_dataset(root.parent, max_rows=2000, max_steps=32)
    assert data.x.ndim == 3
    assert data.x.shape[-1] >= 2
    assert "event" in data.labels
