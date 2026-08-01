import pytest

from autorole.data.intel import intel_root, load_intel_dataset


def test_intel_loader_smoke():
    root = intel_root()
    if not root.exists():
        pytest.skip("Intel Lab data not available")
    data = load_intel_dataset(root.parent, max_rows=2000, max_steps=16, max_nodes=6)
    assert data.x.ndim == 3
    assert data.mask.shape == data.x.shape
    assert data.coords is not None
    assert data.edge_index.shape[0] == 2
    assert data.metadata["graph_provenance"].startswith("registered_coordinate_derived:")
    assert data.metadata["topology_claim"].endswith("not_radio_link_trace")
    assert data.metadata["topology_evidence_class"] == "registered_geometry_derived_policy"


def test_connectivity_mode_refuses_coordinate_fallback_when_threshold_removes_all_edges():
    root = intel_root()
    if not root.exists():
        pytest.skip("Intel Lab data not available")
    with pytest.raises(ValueError, match="refusing coordinate fallback"):
        load_intel_dataset(
            root.parent,
            max_rows=2000,
            max_steps=16,
            max_nodes=6,
            graph_cfg={
                "mode": "connectivity_threshold",
                "connectivity_threshold": 2.0,
                "max_degree": 4,
            },
        )
