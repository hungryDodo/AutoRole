from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from autorole.train.switched_reliability_gate import (
    SwitchedReliabilityConfig,
    _decoder_feature,
    _observability_audit,
    _occupancy_spreads,
)
from autorole.train.switched_reliability_model import (
    ReliabilityGeneratorConfig,
    TRANSFORMS,
    bidder_feature,
    episode_trace_sha256,
    generate_reliability_split,
    reporter_nodes,
)


def test_transforms_are_fixed_orthogonal_and_generator_is_deterministic() -> None:
    identity = np.eye(3)
    for transform in TRANSFORMS:
        np.testing.assert_allclose(transform @ transform.T, identity, atol=0.0)
    config = ReliabilityGeneratorConfig()
    first = generate_reliability_split(config, "train", (0, 1))
    second = generate_reliability_split(config, "train", (0, 1))
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left.local.sensor, right.local.sensor)
        np.testing.assert_array_equal(
            left.local.heartbeat_success, right.local.heartbeat_success
        )
        np.testing.assert_array_equal(
            left.private.payload_success, right.private.payload_success
        )
        assert left.private.switch_indices == (80, 96, 112)
        assert left.local.target_node == left.episode_id % 5
        assert len(reporter_nodes(left.local.target_node)) == 4
        assert episode_trace_sha256(left) == episode_trace_sha256(right)


def test_link_streams_are_independent_and_test_namespace_is_closed() -> None:
    episode = generate_reliability_split(
        ReliabilityGeneratorConfig(), "train", (0,)
    )[0]
    assert not np.array_equal(
        episode.local.heartbeat_success, episode.private.payload_success
    )
    with pytest.raises(ValueError, match="not allowed"):
        generate_reliability_split(ReliabilityGeneratorConfig(), "test", (80,))
    for alias in ("train", "design_spike", "validation"):
        with pytest.raises(ValueError, match="not allowed"):
            generate_reliability_split(
                ReliabilityGeneratorConfig(), alias, (80,)
            )


def test_reserved_ids_reject_before_offset_or_rng_generation(monkeypatch) -> None:
    import autorole.train.switched_reliability_model as module

    monkeypatch.setattr(
        module,
        "_balanced_offsets",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("reserved IDs reached offset generation")
        ),
    )
    with pytest.raises(ValueError, match="not allowed"):
        module.generate_reliability_split(
            ReliabilityGeneratorConfig(), "validation", (80,)
        )


def test_current_ack_and_private_target_cannot_change_current_bidder_feature() -> None:
    episode = generate_reliability_split(
        ReliabilityGeneratorConfig(), "train", (0,)
    )[0]
    step = 80
    baseline = bidder_feature(episode, step, 0, 16)
    heartbeat = episode.local.heartbeat_success.copy()
    heartbeat[step:] = ~heartbeat[step:]
    changed_local = replace(episode.local, heartbeat_success=heartbeat)
    changed_private = replace(
        episode.private,
        target_truth=np.full_like(episode.private.target_truth, 1e30),
        target_observation=episode.private.target_observation.copy(),
    )
    changed_private.target_observation[step] = -1e30
    changed = replace(episode, local=changed_local, private=changed_private)
    np.testing.assert_array_equal(bidder_feature(changed, step, 0, 16), baseline)
    np.testing.assert_array_equal(
        _decoder_feature(changed, step, (1, 2)),
        _decoder_feature(episode, step, (1, 2)),
    )


def test_train_only_observability_and_occupancy_pass_frozen_prerequisite() -> None:
    config = SwitchedReliabilityConfig()
    train = generate_reliability_split(
        config.generator, "train", config.train_episode_ids
    )
    audit = _observability_audit(train, config)
    assert audit["single_prior_ack_auroc"] <= 0.65
    assert audit["causal_ewma_auroc"] >= 0.75
    assert _occupancy_spreads(train)["max_target_conditional"] <= 0.05


def test_nonfrozen_generator_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="frozen v1"):
        generate_reliability_split(
            ReliabilityGeneratorConfig(p_good=0.9), "train", (0,)
        )
