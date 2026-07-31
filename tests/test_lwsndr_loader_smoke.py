import pytest

from autorole.data.lwsndr import discover_lwsndr_files, load_lwsndr_dataset, lwsndr_root


def test_lwsndr_loader_smoke():
    root = lwsndr_root()
    if not root.exists():
        pytest.skip("LWSNDR data not available")
    files = discover_lwsndr_files(root.parent)
    assert files["multihop"]
    data = load_lwsndr_dataset(root.parent)
    assert data.x.shape[-1] == 2
    assert data.coords is None
    assert data.metadata["coordinate_provenance"] == "absent"
    assert "event" in data.labels
    assert data.labels["event"].shape == data.x.shape[:2]
