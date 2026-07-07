from pathlib import Path

import pytest

from autorole.data.intel import load_intel_dataset


def test_intel_loader_smoke():
    root = Path("/home/appuser/projects/datasets/intel_lab_data")
    if not root.exists():
        pytest.skip("Intel Lab data not available")
    data = load_intel_dataset(root.parent, max_rows=2000, max_steps=16, max_nodes=6)
    assert data.x.ndim == 3
    assert data.mask.shape == data.x.shape
    assert data.coords is not None
    assert data.edge_index.shape[0] == 2
