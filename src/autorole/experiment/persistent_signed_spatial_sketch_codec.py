"""Fixed-length integer sketch wire codec and atomic tree merge semantics.

Components are integer linear projections.  One merge sums every supplied frame
in unbounded Python integers and clamps exactly once, so a fixed input set is
independent of child arrival order.  Saturation is sticky and makes a sink frame
explicitly undecodable rather than silently changing the scientific result.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Iterable


WIRE_VERSION = 1
VALID_FLAG = 0x01
SATURATED_FLAG = 0x02
KNOWN_FLAGS = VALID_FLAG | SATURATED_FLAG
INT16_MIN = -(1 << 15)
INT16_MAX = (1 << 15) - 1
UINT8_MAX = (1 << 8) - 1
UINT16_MAX = (1 << 16) - 1
UINT32_MAX = (1 << 32) - 1
HEADER = struct.Struct(">BBHHBBI")
HEADER_BYTES = HEADER.size


def _integer(value: object, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _components(values: Iterable[int], count: int, name: str) -> tuple[int, ...]:
    result = tuple(values)
    if len(result) != count:
        raise ValueError(f"{name} must contain exactly {count} components")
    if any(type(value) is not int for value in result):
        raise ValueError(f"{name} components must be integers")
    return result


def _clamp_int16(value: int) -> tuple[int, bool]:
    if value < INT16_MIN:
        return INT16_MIN, True
    if value > INT16_MAX:
        return INT16_MAX, True
    return value, False


@dataclass(frozen=True)
class SketchSpec:
    component_count: int
    node_count: int = 20
    version: int = WIRE_VERSION
    maximum_depth: int = 3

    def __post_init__(self) -> None:
        _integer(self.component_count, "component_count", 1, 64)
        _integer(self.node_count, "node_count", 1, 32)
        if self.version != WIRE_VERSION:
            raise ValueError(f"version must be {WIRE_VERSION}")
        _integer(self.maximum_depth, "maximum_depth", 1, 3)

    @property
    def wire_bytes(self) -> int:
        return HEADER_BYTES + 2 * self.component_count


@dataclass(frozen=True)
class SketchFrame:
    version: int
    reset_epoch: int
    source_step: int
    source_depth: int
    max_contribution_age: int
    valid: bool
    saturated: bool
    contributor_bitmap: int
    components: tuple[int, ...]

    def __post_init__(self) -> None:
        _integer(self.version, "version", 1, UINT8_MAX)
        _integer(self.reset_epoch, "reset_epoch", 0, UINT16_MAX)
        _integer(self.source_step, "source_step", 0, UINT16_MAX)
        _integer(self.source_depth, "source_depth", 0, UINT8_MAX)
        _integer(self.max_contribution_age, "max_contribution_age", 0, UINT8_MAX)
        if type(self.valid) is not bool or type(self.saturated) is not bool:
            raise ValueError("valid and saturated must be booleans")
        _integer(self.contributor_bitmap, "contributor_bitmap", 0, UINT32_MAX)
        components = tuple(self.components)
        if any(type(value) is not int or not INT16_MIN <= value <= INT16_MAX for value in components):
            raise ValueError("wire components must be signed int16 integers")
        if self.valid:
            if self.contributor_bitmap == 0:
                raise ValueError("a valid sketch needs at least one contributor")
        elif (
            self.saturated
            or self.contributor_bitmap != 0
            or self.max_contribution_age != 0
            or any(components)
        ):
            raise ValueError("an invalid sketch must be an unsaturated all-zero identity")
        object.__setattr__(self, "components", components)

    @property
    def flags(self) -> int:
        return (VALID_FLAG if self.valid else 0) | (SATURATED_FLAG if self.saturated else 0)


class IntegerLinearSketchCodec:
    """Encode one selected candidate and merge delivered direct-child frames."""

    __slots__ = ("spec", "_component_struct")

    def __init__(self, spec: SketchSpec) -> None:
        if not isinstance(spec, SketchSpec):
            raise TypeError("spec must be SketchSpec")
        self.spec = spec
        self._component_struct = struct.Struct(f">{spec.component_count}h")

    @property
    def wire_bytes(self) -> int:
        return self.spec.wire_bytes

    def empty_frame(
        self, *, reset_epoch: int, source_step: int, source_depth: int,
    ) -> SketchFrame:
        """Return the additive identity after reset or without a held sample."""

        frame = SketchFrame(
            version=self.spec.version,
            reset_epoch=_integer(reset_epoch, "reset_epoch", 0, UINT16_MAX),
            source_step=_integer(source_step, "source_step", 0, UINT16_MAX),
            source_depth=_integer(source_depth, "source_depth", 0, self.spec.maximum_depth),
            max_contribution_age=0,
            valid=False,
            saturated=False,
            contributor_bitmap=0,
            components=(0,) * self.spec.component_count,
        )
        return frame

    def local_frame(
        self,
        *,
        node: int,
        source_step: int,
        source_depth: int,
        reset_epoch: int,
        contribution_age: int,
        components: Iterable[int],
    ) -> SketchFrame:
        """Create one paid local contribution, clamping once at the wire boundary."""

        node = _integer(node, "node", 0, self.spec.node_count - 1)
        raw = _components(components, self.spec.component_count, "components")
        clipped_rows = tuple(_clamp_int16(value) for value in raw)
        return SketchFrame(
            version=self.spec.version,
            reset_epoch=_integer(reset_epoch, "reset_epoch", 0, UINT16_MAX),
            source_step=_integer(source_step, "source_step", 0, UINT16_MAX),
            source_depth=_integer(source_depth, "source_depth", 0, self.spec.maximum_depth),
            max_contribution_age=_integer(contribution_age, "contribution_age", 0, UINT8_MAX),
            valid=True,
            saturated=any(row[1] for row in clipped_rows),
            contributor_bitmap=1 << node,
            components=tuple(row[0] for row in clipped_rows),
        )

    def encode(self, frame: SketchFrame) -> bytes:
        self.validate_frame(frame)
        header = HEADER.pack(
            frame.version,
            frame.flags,
            frame.reset_epoch,
            frame.source_step,
            frame.source_depth,
            frame.max_contribution_age,
            frame.contributor_bitmap,
        )
        payload = header + self._component_struct.pack(*frame.components)
        if len(payload) != self.wire_bytes:
            raise RuntimeError("fixed-length sketch encoder produced the wrong size")
        return payload

    def decode(self, payload: bytes | bytearray | memoryview) -> SketchFrame:
        raw = bytes(payload)
        if len(raw) != self.wire_bytes:
            raise ValueError(f"sketch payload must be exactly {self.wire_bytes} bytes")
        version, flags, reset, step, depth, age, bitmap = HEADER.unpack_from(raw)
        if flags & ~KNOWN_FLAGS:
            raise ValueError("sketch payload contains reserved flags")
        frame = SketchFrame(
            version=version,
            reset_epoch=reset,
            source_step=step,
            source_depth=depth,
            max_contribution_age=age,
            valid=bool(flags & VALID_FLAG),
            saturated=bool(flags & SATURATED_FLAG),
            contributor_bitmap=bitmap,
            components=self._component_struct.unpack_from(raw, HEADER_BYTES),
        )
        self.validate_frame(frame)
        return frame

    def validate_frame(self, frame: SketchFrame) -> None:
        if not isinstance(frame, SketchFrame):
            raise TypeError("frame must be SketchFrame")
        if frame.version != self.spec.version:
            raise ValueError("sketch wire version differs from the selected codec")
        if len(frame.components) != self.spec.component_count:
            raise ValueError("sketch component count differs from the selected codec")
        if frame.source_depth > self.spec.maximum_depth:
            raise ValueError("sketch source depth exceeds the tree limit")
        if frame.contributor_bitmap >> self.spec.node_count:
            raise ValueError("sketch contributor bitmap contains an unknown node")

    def merge_store_and_forward(
        self,
        local_frame: SketchFrame,
        child_frames: Iterable[tuple[int, SketchFrame]],
        *,
        sender_node: int,
        sender_depth: int,
        allowed_children: Iterable[int],
        source_step: int,
        reset_epoch: int,
    ) -> SketchFrame:
        """Build a non-sink frame from child frames released one step later.

        The iterable is materialized and validated before arithmetic.  Duplicate
        direct-child IDs, overlapping descendant bitmaps, old steps and old reset
        epochs all fail closed.  Every represented child contribution ages by one.
        """

        return self._merge(
            local_frame, child_frames,
            sender_node=sender_node, sender_depth=sender_depth,
            allowed_children=allowed_children, source_step=source_step,
            reset_epoch=reset_epoch, child_step_delay=1,
        )

    def fold_sink_step_end(
        self,
        local_frame: SketchFrame,
        child_frames: Iterable[tuple[int, SketchFrame]],
        *,
        sink_node: int,
        allowed_children: Iterable[int],
        source_step: int,
        reset_epoch: int,
    ) -> SketchFrame:
        """Fold complete child frames delivered to the sink by 95 ms this step.

        This is the sole zero-delay fold: node 0 consumes the physical delivery at
        the evaluator-only step-end cut and does not transmit a new aggregate.
        """

        return self._merge(
            local_frame, child_frames,
            sender_node=sink_node, sender_depth=0,
            allowed_children=allowed_children, source_step=source_step,
            reset_epoch=reset_epoch, child_step_delay=0,
        )

    def fold_direct_step_end(
        self,
        local_frame: SketchFrame,
        source_frames: Iterable[tuple[int, SketchFrame]],
        *,
        sink_node: int,
        source_depths: Iterable[int],
        source_step: int,
        reset_epoch: int,
    ) -> SketchFrame:
        """Fold current local-origin frames delivered over opaque H<=3 routes.

        Unlike tree aggregation, each remote frame still represents exactly its
        origin node.  Multi-hop transport may forward it unchanged, but it does
        not age within the 95 ms step-end cut or become relay logical work here.
        """

        sink = _integer(sink_node, "sink_node", 0, self.spec.node_count - 1)
        step = _integer(source_step, "source_step", 0, UINT16_MAX)
        reset = _integer(reset_epoch, "reset_epoch", 0, UINT16_MAX)
        depths = tuple(source_depths)
        if len(depths) != self.spec.node_count or any(
            type(depth) is not int or not 0 <= depth <= self.spec.maximum_depth
            for depth in depths
        ):
            raise ValueError("source_depths must cover the exact H<=3 node roster")
        if depths[sink] != 0:
            raise ValueError("the direct-fold sink must have depth zero")
        self._validate_merge_input(
            local_frame,
            expected_step=step,
            expected_reset=reset,
            expected_depth=0,
            name="local_frame",
        )
        if local_frame.valid and local_frame.contributor_bitmap != 1 << sink:
            raise ValueError("valid local_frame must represent exactly the sink")
        delivered = tuple(source_frames)
        sources = tuple(source for source, _ in delivered)
        if (
            any(type(source) is not int or not 0 <= source < self.spec.node_count for source in sources)
            or sink in sources
            or len(sources) != len(set(sources))
        ):
            raise ValueError("direct source frames must be unique known non-sink nodes")
        frames = [local_frame]
        occupied = local_frame.contributor_bitmap
        for source, frame in delivered:
            self._validate_merge_input(
                frame,
                expected_step=step,
                expected_reset=reset,
                expected_depth=depths[source],
                name=f"source {source}",
            )
            if (
                not frame.valid
                or frame.contributor_bitmap != 1 << source
                or frame.max_contribution_age != 0
                or occupied & frame.contributor_bitmap
            ):
                raise ValueError("direct frame must contain one current unique origin")
            occupied |= frame.contributor_bitmap
            frames.append(frame)
        valid_frames = tuple(frame for frame in frames if frame.valid)
        if not valid_frames:
            return self.empty_frame(
                reset_epoch=reset, source_step=step, source_depth=0
            )
        raw_sums = tuple(
            sum(frame.components[index] for frame in valid_frames)
            for index in range(self.spec.component_count)
        )
        clipped = tuple(_clamp_int16(value) for value in raw_sums)
        return SketchFrame(
            version=self.spec.version,
            reset_epoch=reset,
            source_step=step,
            source_depth=0,
            max_contribution_age=0,
            valid=True,
            saturated=(
                any(frame.saturated for frame in valid_frames)
                or any(row[1] for row in clipped)
            ),
            contributor_bitmap=occupied,
            components=tuple(row[0] for row in clipped),
        )

    def _merge(
        self,
        local_frame: SketchFrame,
        child_frames: Iterable[tuple[int, SketchFrame]],
        *,
        sender_node: int,
        sender_depth: int,
        allowed_children: Iterable[int],
        source_step: int,
        reset_epoch: int,
        child_step_delay: int,
    ) -> SketchFrame:
        if child_step_delay not in (0, 1):
            raise ValueError("child_step_delay must encode sink-fold or parent-mailbox semantics")

        sender = _integer(sender_node, "sender_node", 0, self.spec.node_count - 1)
        depth = _integer(sender_depth, "sender_depth", 0, self.spec.maximum_depth)
        step = _integer(source_step, "source_step", 0, UINT16_MAX)
        reset = _integer(reset_epoch, "reset_epoch", 0, UINT16_MAX)
        if child_step_delay == 0 and depth != 0:
            raise ValueError("only the root sink may fold a same-step delivery")
        allowed = tuple(allowed_children)
        if any(type(child) is not int or not 0 <= child < self.spec.node_count for child in allowed):
            raise ValueError("allowed_children contains an unknown node")
        if len(set(allowed)) != len(allowed) or sender in allowed:
            raise ValueError("allowed_children must be unique and exclude the sender")
        delivered = tuple(child_frames)
        child_ids = tuple(row[0] for row in delivered)
        if any(type(child) is not int for child in child_ids) or len(set(child_ids)) != len(child_ids):
            raise ValueError("a direct child may be merged at most once per step")
        if not set(child_ids).issubset(allowed):
            raise ValueError("a delivered frame does not belong to a direct child")
        self._validate_merge_input(
            local_frame, expected_step=step, expected_reset=reset,
            expected_depth=depth, name="local_frame",
        )
        if local_frame.valid and local_frame.contributor_bitmap != 1 << sender:
            raise ValueError("valid local_frame must represent exactly the sender")
        frames = [local_frame]
        contribution_ages = [local_frame.max_contribution_age]
        occupied = local_frame.contributor_bitmap
        for child, frame in delivered:
            self._validate_merge_input(
                frame, expected_step=step - child_step_delay, expected_reset=reset,
                expected_depth=depth + 1, name=f"child {child}",
            )
            if frame.contributor_bitmap & (1 << sender):
                raise ValueError("child sketch illegally contains the sender contribution")
            if occupied & frame.contributor_bitmap:
                raise ValueError("child sketches contain duplicate contributors")
            occupied |= frame.contributor_bitmap
            frames.append(frame)
            age = frame.max_contribution_age + child_step_delay
            if age > UINT8_MAX:
                raise ValueError("child contribution age overflows the fixed wire field")
            contribution_ages.append(age)
        valid_frames = tuple(frame for frame in frames if frame.valid)
        if not valid_frames:
            return self.empty_frame(reset_epoch=reset, source_step=step, source_depth=depth)
        raw_sums = tuple(
            sum(frame.components[index] for frame in valid_frames)
            for index in range(self.spec.component_count)
        )
        clipped = tuple(_clamp_int16(value) for value in raw_sums)
        return SketchFrame(
            version=self.spec.version,
            reset_epoch=reset,
            source_step=step,
            source_depth=depth,
            max_contribution_age=max(
                age for frame, age in zip(frames, contribution_ages) if frame.valid
            ),
            valid=True,
            saturated=(
                any(frame.saturated for frame in valid_frames)
                or any(row[1] for row in clipped)
            ),
            contributor_bitmap=occupied,
            components=tuple(row[0] for row in clipped),
        )

    def require_decodable(
        self, frame: SketchFrame, *, maximum_contribution_age: int = UINT8_MAX,
    ) -> tuple[int, ...]:
        self.validate_frame(frame)
        maximum_age = _integer(maximum_contribution_age, "maximum_contribution_age", 0, UINT8_MAX)
        if not frame.valid:
            raise RuntimeError("empty spatial sketch is not decodable")
        if frame.saturated:
            raise RuntimeError("saturated spatial sketch is not decodable")
        if frame.max_contribution_age > maximum_age:
            raise RuntimeError("spatial sketch exceeds the decoder age bound")
        return frame.components

    def _validate_merge_input(
        self,
        frame: SketchFrame,
        *,
        expected_step: int,
        expected_reset: int,
        expected_depth: int,
        name: str,
    ) -> None:
        self.validate_frame(frame)
        if frame.source_step != expected_step:
            raise ValueError(f"{name} is from an old or future step")
        if frame.reset_epoch != expected_reset:
            raise ValueError(f"{name} is from a different reset epoch")
        if expected_depth > self.spec.maximum_depth or frame.source_depth != expected_depth:
            raise ValueError(f"{name} source depth violates store-and-forward order")


class StoreAndForwardAccumulator:
    """Collect delivered child frames and finalize exactly one atomic merge."""

    __slots__ = (
        "_allowed", "_children", "_codec", "_finalized", "_local", "_reset",
        "_sender", "_step", "_depth",
    )

    def __init__(
        self,
        codec: IntegerLinearSketchCodec,
        local_frame: SketchFrame,
        *,
        sender_node: int,
        sender_depth: int,
        allowed_children: Iterable[int],
        source_step: int,
        reset_epoch: int,
    ) -> None:
        if not isinstance(codec, IntegerLinearSketchCodec):
            raise TypeError("codec must be IntegerLinearSketchCodec")
        self._codec = codec
        self._local = local_frame
        self._sender = sender_node
        self._depth = sender_depth
        self._allowed = tuple(allowed_children)
        self._step = source_step
        self._reset = reset_epoch
        self._children: list[tuple[int, SketchFrame]] = []
        self._finalized = False

    def add_child(self, child_node: int, frame: SketchFrame) -> None:
        if self._finalized:
            raise RuntimeError("cannot add a child after accumulator finalization")
        if child_node in (row[0] for row in self._children):
            raise ValueError("a direct child may be added only once")
        self._children.append((child_node, frame))

    def finalize(self) -> SketchFrame:
        if self._finalized:
            raise RuntimeError("store-and-forward accumulator may finalize only once")
        self._finalized = True
        return self._codec.merge_store_and_forward(
            self._local, self._children,
            sender_node=self._sender, sender_depth=self._depth,
            allowed_children=self._allowed, source_step=self._step,
            reset_epoch=self._reset,
        )


SpatialSketchCodec = IntegerLinearSketchCodec

__all__ = [
    "HEADER_BYTES", "INT16_MAX", "INT16_MIN", "KNOWN_FLAGS", "SATURATED_FLAG",
    "UINT8_MAX", "UINT16_MAX", "UINT32_MAX", "VALID_FLAG", "WIRE_VERSION",
    "IntegerLinearSketchCodec", "SketchFrame", "SketchSpec", "SpatialSketchCodec",
    "StoreAndForwardAccumulator",
]
