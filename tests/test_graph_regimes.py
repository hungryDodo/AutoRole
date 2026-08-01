import numpy as np
import pytest

from autorole.graph.regimes import (
    EDGE_INDEX_DIRECTION,
    REGIME_SCHEMA,
    RealTopology,
    TopologyRegime,
    topology_sha256,
)
from autorole.graph.topology import is_connected, named_topology


def _real_topology() -> RealTopology:
    edges = np.asarray(
        [
            [0, 2, 3, 1],
            [1, 1, 2, 3],
        ],
        dtype=np.int64,
    )
    return RealTopology.from_edge_index(
        edges,
        num_nodes=4,
        max_neighbors=3,
        edge_weight=np.asarray([0.5, 0.25, 1.0, 0.5], dtype=np.float32),
        family="fixture_measured",
        provenance={"dataset": "fixture", "source": "connectivity.csv"},
    )


def test_real_edge_index_uses_source_to_destination_mailbox_contract() -> None:
    real = _real_topology()

    assert real.topology.neighbors[0].tolist() == [-1, -1, -1]
    assert real.topology.neighbors[1].tolist() == [0, 2, -1]
    assert real.topology.neighbors[2].tolist() == [3, -1, -1]
    assert real.topology.neighbors[3].tolist() == [1, -1, -1]
    np.testing.assert_allclose(real.topology.distances[1, :2], [2.0, 4.0])
    assert real.provenance["direction_contract"] == EDGE_INDEX_DIRECTION
    assert len(real.graph_hash) == 64


def test_real_regime_preserves_complete_graph_and_source_provenance() -> None:
    real = _real_topology()
    selected = TopologyRegime.real(real, selection_seed=19).sample(episode=8)

    assert selected.regime == "real"
    assert selected.origin == "dataset_nonvirtual"
    assert selected.family == "fixture_measured"
    assert selected.seed is None
    assert selected.graph_hash == real.graph_hash
    np.testing.assert_array_equal(selected.topology.neighbors, real.topology.neighbors)
    assert not selected.topology.neighbors.flags.writeable
    assert selected.provenance["source"]["dataset"] == "fixture"
    assert selected.provenance["direction_contract"] == EDGE_INDEX_DIRECTION

    manifest = selected.manifest()
    assert manifest["schema"] == REGIME_SCHEMA
    assert manifest["episode"] == 8
    assert manifest["split"] == "train"
    assert manifest["graph_hash"] == topology_sha256(selected.topology)


def test_seeded_virtual_selection_is_deterministic_and_records_graph_seed() -> None:
    first_regime = TopologyRegime.seeded_virtual(
        num_nodes=6,
        max_neighbors=5,
        train_families=("random_connected", "ring"),
        held_out_families=("star",),
        selection_seed=23,
    )
    second_regime = TopologyRegime.seeded_virtual(
        num_nodes=6,
        max_neighbors=5,
        train_families=("ring", "random_connected"),
        held_out_families=("star",),
        selection_seed=23,
    )

    first = first_regime.sample(episode=11, split="train")
    second = second_regime.sample(episode=11, split="train")
    assert (first.family, first.seed, first.graph_hash) == (
        second.family,
        second.seed,
        second.graph_hash,
    )
    np.testing.assert_array_equal(first.topology.neighbors, second.topology.neighbors)
    assert first.origin == "seeded_virtual"
    assert first.seed is not None
    assert first.provenance["graph_seed"] == first.seed
    assert first.provenance["source"]["generator"].endswith("named_topology")

    another_episode = first_regime.sample(episode=12, split="train")
    assert another_episode.seed != first.seed


def test_large_virtual_regime_preserves_connected_contract_after_degree_bound() -> None:
    regime = TopologyRegime.seeded_virtual(
        num_nodes=54,
        max_neighbors=4,
        train_families=("ring", "random_connected"),
        held_out_families=("line",),
        selection_seed=23,
    )

    for episode in range(32):
        split = "train" if episode < 16 else "test"
        assert is_connected(regime.sample(episode, split=split).topology)

    with pytest.raises(ValueError, match="star topology exceeds"):
        TopologyRegime.seeded_virtual(
            num_nodes=54,
            max_neighbors=4,
            train_families=("ring",),
            held_out_families=("star",),
        )


def test_held_out_family_cannot_enter_training_or_validation() -> None:
    with pytest.raises(ValueError, match="leak"):
        TopologyRegime.seeded_virtual(
            num_nodes=5,
            max_neighbors=4,
            train_families=("ring", "star"),
            held_out_families=("star",),
        )

    regime = TopologyRegime.seeded_virtual(
        num_nodes=5,
        max_neighbors=4,
        train_families=("ring", "random_connected"),
        held_out_families=("line", "star"),
        selection_seed=7,
    )
    for split in ("train", "val"):
        with pytest.raises(ValueError, match="held-out"):
            regime.sample(episode=0, split=split, virtual_family="star")
    with pytest.raises(ValueError, match="undeclared"):
        regime.sample(episode=0, split="train", virtual_family="mesh")

    test_sample = regime.sample(episode=0, split="test")
    assert test_sample.family in {"line", "star"}
    assert test_sample.split == "test"


def test_hybrid_selects_one_whole_source_graph_per_episode() -> None:
    real = _real_topology()
    kwargs = {
        "num_nodes": 4,
        "max_neighbors": 3,
        "train_families": ("ring", "random_connected"),
        "held_out_families": ("star",),
        "selection_seed": 101,
        "virtual_probability": 0.5,
        "extra_edge_probability": 0.4,
    }
    first_regime = TopologyRegime.episode_hybrid(real, **kwargs)
    second_regime = TopologyRegime.episode_hybrid(real, **kwargs)
    origins = set()

    for episode in range(64):
        first = first_regime.sample(episode)
        second = second_regime.sample(episode)
        origins.add(first.origin)
        assert (first.origin, first.family, first.seed, first.graph_hash) == (
            second.origin,
            second.family,
            second.seed,
            second.graph_hash,
        )
        assert (
            first.provenance["composition"]
            == "whole_episode_single_origin_no_edge_mixing"
        )
        if first.origin == "dataset_nonvirtual":
            assert first.seed is None
            assert first.graph_hash == real.graph_hash
            np.testing.assert_array_equal(
                first.topology.neighbors, real.topology.neighbors
            )
        else:
            assert first.seed is not None
            regenerated = named_topology(
                4,
                first.family,
                max_neighbors=3,
                seed=first.seed,
                extra_edge_prob=0.4,
            )
            assert first.graph_hash == topology_sha256(regenerated)

    assert origins == {"dataset_nonvirtual", "seeded_virtual"}


def test_hybrid_rejects_node_count_mismatch_and_real_family_leakage() -> None:
    real = _real_topology()
    with pytest.raises(ValueError, match="same node count"):
        TopologyRegime.episode_hybrid(
            real,
            num_nodes=5,
            max_neighbors=4,
            train_families=("ring",),
        )

    held_out_real = TopologyRegime.real(
        real,
        held_out_families=("fixture_measured",),
    )
    with pytest.raises(ValueError, match="held-out"):
        held_out_real.sample(episode=0, split="train")
    assert held_out_real.sample(episode=0, split="test").origin == "dataset_nonvirtual"


def test_graph_hash_captures_edge_direction() -> None:
    forward = RealTopology.from_edge_index(
        np.asarray([[0], [1]], dtype=np.int64),
        num_nodes=2,
        max_neighbors=1,
        family="forward",
        provenance={"source": "fixture"},
    )
    reverse = RealTopology.from_edge_index(
        np.asarray([[1], [0]], dtype=np.int64),
        num_nodes=2,
        max_neighbors=1,
        family="reverse",
        provenance={"source": "fixture"},
    )

    assert forward.topology.neighbors[1, 0] == 0
    assert reverse.topology.neighbors[0, 0] == 1
    assert forward.graph_hash != reverse.graph_hash
