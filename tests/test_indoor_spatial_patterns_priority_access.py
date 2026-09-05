from __future__ import annotations

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_priority_access import (
    PriorityCodec,
    encode_priorities,
    fit_priority_codec,
    select_priority_timer,
)


def test_fit_and_encoding_are_finite_monotone_and_bounded() -> None:
    scores = np.linspace(0.001, 4.0, 400).reshape(40, 10)
    codec = fit_priority_codec(scores)
    assert codec.lower_scale > 0
    assert codec.upper_scale > codec.lower_scale
    for bits in (2, 4, 8):
        buckets, saturated = encode_priorities(
            np.asarray((0.0, codec.lower_scale, codec.upper_scale, codec.upper_scale * 2)),
            codec,
            bits=bits,
        )
        assert np.all(np.diff(buckets) >= 0)
        assert buckets.min() == 0
        assert buckets.max() == (1 << bits) - 1
        assert saturated == 1


def test_timer_uses_bucket_then_unique_node_id_and_accounts_waiting() -> None:
    active = np.asarray((5, 1, 3, 7), dtype=np.int64)
    priorities = np.asarray((9.0, 9.0, 4.0, 1.0))
    codec = PriorityCodec(1.0, 9.0)
    result = select_priority_timer(active, priorities, 2, codec, bits=2, node_count=13)
    assert result.chosen.tolist() == [1, 5]
    cutoff = max(result.timer_indices[0], result.timer_indices[1])
    assert result.elapsed_minislots == cutoff + 1
    assert result.listening_node_minislots == int(
        np.sum(np.minimum(result.timer_indices, cutoff) + 1)
    )
    assert result.tied_nodes >= 1
    assert result.grant_receptions == 7  # winners receive 1+2, two losers receive two.


def test_timer_result_is_invariant_to_input_order() -> None:
    active = np.asarray((2, 6, 9, 11, 4), dtype=np.int64)
    priority = np.asarray((0.2, 5.0, 1.0, 5.0, 0.7))
    codec = PriorityCodec(0.1, 5.0)
    left = select_priority_timer(active, priority, 3, codec, bits=4, node_count=13)
    permutation = np.asarray((3, 0, 4, 1, 2))
    right = select_priority_timer(
        active[permutation], priority[permutation], 3, codec, bits=4, node_count=13
    )
    assert left.chosen.tolist() == right.chosen.tolist()
    assert left.elapsed_minislots == right.elapsed_minislots
    assert left.listening_node_minislots == right.listening_node_minislots


def test_bad_codec_and_timer_inputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="codec"):
        PriorityCodec(1.0, 1.0)
    with pytest.raises(ValueError, match="fit input"):
        fit_priority_codec(np.zeros((20, 20)))
    with pytest.raises(ValueError, match="encoding"):
        encode_priorities(np.asarray((1.0, -1.0)), PriorityCodec(1.0, 2.0), bits=4)
    with pytest.raises(ValueError, match="timer input"):
        select_priority_timer(
            np.asarray((1, 1)),
            np.asarray((1.0, 2.0)),
            1,
            PriorityCodec(1.0, 2.0),
            bits=4,
            node_count=13,
        )
