from __future__ import annotations

from dataclasses import replace

import pytest

from autorole.experiment.persistent_signed_spatial_sketch_codec import (
    HEADER_BYTES,
    INT16_MAX,
    IntegerLinearSketchCodec,
    SketchSpec,
    StoreAndForwardAccumulator,
)


@pytest.mark.parametrize("components", (4, 6, 8))
def test_fixed_length_wire_round_trip_is_bit_exact(components: int) -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=components))
    values = tuple((-32768, -17, 0, 32767)[index % 4] for index in range(components))
    frame = codec.local_frame(
        node=7,
        source_step=23,
        source_depth=2,
        reset_epoch=11,
        contribution_age=5,
        components=values,
    )
    payload = codec.encode(frame)
    assert codec.wire_bytes == HEADER_BYTES + 2 * components
    assert len(payload) == codec.wire_bytes
    assert codec.decode(payload) == frame
    assert codec.encode(codec.decode(payload)) == payload

    with pytest.raises(ValueError, match="exactly"):
        codec.decode(payload + b"\x00")
    reserved = bytearray(payload)
    reserved[1] |= 0x80
    with pytest.raises(ValueError, match="reserved flags"):
        codec.decode(reserved)


def _local(
    codec: IntegerLinearSketchCodec,
    node: int,
    *,
    step: int,
    depth: int,
    age: int = 0,
    values: tuple[int, ...] = (1, 2, 3),
    reset: int = 7,
):
    return codec.local_frame(
        node=node,
        source_step=step,
        source_depth=depth,
        reset_epoch=reset,
        contribution_age=age,
        components=values,
    )


def test_parent_merge_is_order_invariant_and_advances_child_age_once() -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=3, node_count=6))
    local = _local(codec, 1, step=5, depth=1, values=(10, 20, -5))
    child2 = _local(codec, 2, step=4, depth=2, age=0, values=(1, -2, 3))
    child3 = _local(codec, 3, step=4, depth=2, age=2, values=(-4, 5, 7))
    keyword = {
        "sender_node": 1,
        "sender_depth": 1,
        "allowed_children": (2, 3, 4),
        "source_step": 5,
        "reset_epoch": 7,
    }
    forward = codec.merge_store_and_forward(local, ((2, child2), (3, child3)), **keyword)
    reverse = codec.merge_store_and_forward(local, ((3, child3), (2, child2)), **keyword)
    assert forward == reverse
    assert forward.components == (7, 23, 5)
    assert forward.contributor_bitmap == (1 << 1) | (1 << 2) | (1 << 3)
    assert forward.source_step == 5
    assert forward.source_depth == 1
    assert forward.max_contribution_age == 3
    assert not forward.saturated


def test_cross_step_age_is_zero_one_two_for_depth_one_two_three() -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=2, node_count=4))

    depth3_at_10 = _local(codec, 3, step=10, depth=3, values=(3, 30))
    depth2_empty = codec.empty_frame(reset_epoch=7, source_step=11, source_depth=2)
    depth2_at_11 = codec.merge_store_and_forward(
        depth2_empty,
        ((3, depth3_at_10),),
        sender_node=2,
        sender_depth=2,
        allowed_children=(3,),
        source_step=11,
        reset_epoch=7,
    )
    assert depth2_at_11.max_contribution_age == 1

    depth1_local = _local(codec, 1, step=12, depth=1, values=(1, 10))
    depth1_at_12 = codec.merge_store_and_forward(
        depth1_local,
        ((2, depth2_at_11),),
        sender_node=1,
        sender_depth=1,
        allowed_children=(2,),
        source_step=12,
        reset_epoch=7,
    )
    assert depth1_at_12.max_contribution_age == 2

    root_local = _local(codec, 0, step=12, depth=0, values=(0, 0))
    sink = codec.fold_sink_step_end(
        root_local,
        ((1, depth1_at_12),),
        sink_node=0,
        allowed_children=(1,),
        source_step=12,
        reset_epoch=7,
    )
    assert sink.max_contribution_age == 2

    depth1_current = _local(codec, 1, step=12, depth=1, values=(1, 10))
    direct_sink = codec.fold_sink_step_end(
        root_local,
        ((1, depth1_current),),
        sink_node=0,
        allowed_children=(1,),
        source_step=12,
        reset_epoch=7,
    )
    assert direct_sink.max_contribution_age == 0


def test_old_same_step_duplicate_overlap_and_reset_inputs_fail_closed() -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=3, node_count=6))
    local = _local(codec, 1, step=5, depth=1)
    child = _local(codec, 2, step=4, depth=2)
    keyword = {
        "sender_node": 1,
        "sender_depth": 1,
        "allowed_children": (2, 3),
        "source_step": 5,
        "reset_epoch": 7,
    }
    with pytest.raises(ValueError, match="old or future"):
        codec.merge_store_and_forward(local, ((2, replace(child, source_step=5)),), **keyword)
    with pytest.raises(ValueError, match="old or future"):
        codec.merge_store_and_forward(local, ((2, replace(child, source_step=3)),), **keyword)
    with pytest.raises(ValueError, match="different reset epoch"):
        codec.merge_store_and_forward(local, ((2, replace(child, reset_epoch=6)),), **keyword)
    with pytest.raises(ValueError, match="at most once"):
        codec.merge_store_and_forward(local, ((2, child), (2, child)), **keyword)
    with pytest.raises(ValueError, match="duplicate contributors"):
        codec.merge_store_and_forward(local, ((2, child), (3, child)), **keyword)
    with pytest.raises(ValueError, match="old or future"):
        codec.fold_sink_step_end(
            _local(codec, 0, step=5, depth=0),
            ((1, _local(codec, 1, step=4, depth=1)),),
            sink_node=0,
            allowed_children=(1,),
            source_step=5,
            reset_epoch=7,
        )


def test_atomic_sum_clamps_once_and_saturation_is_sticky_and_undecodable() -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=1, node_count=5))
    local = _local(codec, 1, step=5, depth=1, values=(30_000,))
    positive = _local(codec, 2, step=4, depth=2, values=(30_000,))
    negative = _local(codec, 3, step=4, depth=2, values=(-30_000,))
    keyword = {
        "sender_node": 1,
        "sender_depth": 1,
        "allowed_children": (2, 3),
        "source_step": 5,
        "reset_epoch": 7,
    }
    balanced = codec.merge_store_and_forward(
        local, ((2, positive), (3, negative)), **keyword,
    )
    balanced_reverse = codec.merge_store_and_forward(
        local, ((3, negative), (2, positive)), **keyword,
    )
    assert balanced == balanced_reverse
    assert balanced.components == (30_000,)
    assert not balanced.saturated
    assert codec.require_decodable(balanced) == (30_000,)

    saturated = codec.merge_store_and_forward(local, ((2, positive),), **keyword)
    assert saturated.components == (INT16_MAX,)
    assert saturated.saturated
    with pytest.raises(RuntimeError, match="saturated"):
        codec.require_decodable(saturated)

    locally_saturated = _local(codec, 1, step=5, depth=1, values=(40_000,))
    sticky = codec.merge_store_and_forward(locally_saturated, (), **keyword)
    assert sticky.saturated


def test_empty_reset_identity_and_accumulator_finalize_once() -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=2, node_count=4))
    empty = codec.empty_frame(reset_epoch=9, source_step=8, source_depth=1)
    assert codec.decode(codec.encode(empty)) == empty
    accumulator = StoreAndForwardAccumulator(
        codec,
        _local(codec, 1, step=8, depth=1, reset=9, values=(1, 2)),
        sender_node=1,
        sender_depth=1,
        allowed_children=(2,),
        source_step=8,
        reset_epoch=9,
    )
    child = _local(codec, 2, step=7, depth=2, reset=9, values=(3, 4))
    accumulator.add_child(2, child)
    with pytest.raises(ValueError, match="only once"):
        accumulator.add_child(2, child)
    result = accumulator.finalize()
    assert result.components == (4, 6)
    with pytest.raises(RuntimeError, match="finalize only once"):
        accumulator.finalize()
    with pytest.raises(RuntimeError, match="after accumulator finalization"):
        accumulator.add_child(2, child)


def test_direct_step_end_fold_accepts_only_unique_current_single_origin_frames() -> None:
    codec = IntegerLinearSketchCodec(SketchSpec(component_count=2, node_count=4))
    local = codec.local_frame(
        node=0, source_step=3, source_depth=0, reset_epoch=0,
        contribution_age=0, components=(2, 4),
    )
    remote = codec.local_frame(
        node=2, source_step=3, source_depth=2, reset_epoch=0,
        contribution_age=0, components=(5, -1),
    )
    folded = codec.fold_direct_step_end(
        local, ((2, remote),), sink_node=0, source_depths=(0, 1, 2, 1),
        source_step=3, reset_epoch=0,
    )
    assert folded.components == (7, 3)
    assert folded.contributor_bitmap == (1 << 0) | (1 << 2)
    assert folded.max_contribution_age == 0
    with pytest.raises(ValueError, match="one current unique origin"):
        codec.fold_direct_step_end(
            local, ((2, replace(remote, max_contribution_age=1)),),
            sink_node=0, source_depths=(0, 1, 2, 1),
            source_step=3, reset_epoch=0,
        )
    with pytest.raises(ValueError, match="unique known"):
        codec.fold_direct_step_end(
            local, ((2, remote), (2, remote)), sink_node=0,
            source_depths=(0, 1, 2, 1), source_step=3, reset_epoch=0,
        )
