"""Source-free chronological-bin features for WEAR frontend snapshots.

Cost fields describe the declared C transform's operations and array payloads;
they are not measurements of Python work, target RAM, cycles or energy.
"""
from __future__ import annotations

from autorole.data.wear_logical import CausalAccelFrontend, round_div_half_away

_WINDOW = 100
_SNAPSHOT_BYTES = 402
_COST_FIELDS = (
    "slot_visits", "axis_sum_additions", "valid_count_additions",
    "integer_divisions", "tuple_comparisons", "axis_comparisons",
    "tuple_copies", "feature_stores", "scratch_payload_bytes",
    "serialized_state_bytes",
)
_FAMILIES = {"SUMMARY_PADDED", "TEMPORAL", "SORTED"}


def _empty_cost() -> dict[str, int]:
    return {field: 0 for field in _COST_FIELDS}


def _decode(snapshot: bytes) -> tuple[int, list[tuple[int, int, int] | None]]:
    """Validate and right-align the retained logical ring in 100 slots."""
    if not isinstance(snapshot, bytes) or len(snapshot) != _SNAPSHOT_BYTES:
        raise ValueError("snapshot must be exactly 402 bytes")
    next_tick = int.from_bytes(snapshot[:2], "little")
    raw_codes = snapshot[2:302]
    raw_valid = snapshot[302:]
    codes: list[tuple[int, int, int]] = []
    for offset in range(0, 300, 3):
        triple = tuple(value if value < 128 else value - 256 for value in raw_codes[offset:offset + 3])
        if any(value == -128 for value in triple):
            raise ValueError("snapshot codes must be in [-127, 127]")
        codes.append(triple)
    if any(value not in (0, 1) for value in raw_valid):
        raise ValueError("snapshot validity must be zero or one")

    retained = min(next_tick, _WINDOW)
    first_tick = next_tick - retained
    chronological: list[tuple[int, int, int] | None] = [None] * (_WINDOW - retained)
    active_slots = set()
    for tick in range(first_tick, next_tick):
        slot = tick % _WINDOW
        active_slots.add(slot)
        if raw_valid[slot]:
            chronological.append(codes[slot])
        else:
            if codes[slot] != (0, 0, 0):
                raise ValueError("invalid snapshot payload must be zero")
            chronological.append(None)
    for slot in range(_WINDOW):
        if slot not in active_slots and (raw_valid[slot] or codes[slot] != (0, 0, 0)):
            raise ValueError("unused warmup snapshot slot must be zero")
    return next_tick, chronological


def _original18(chronological: list[tuple[int, int, int] | None]) -> list[int]:
    """Replay only retained events through the public frozen frontend API."""
    frontend = CausalAccelFrontend()
    for tick, triple in enumerate(chronological):
        frontend.step(tick, (0, 0, 0) if triple is None else triple, observed=triple is not None)
    return frontend.features()


def _append_temporal(chronological: list[tuple[int, int, int] | None], cost: dict[str, int]) -> list[int]:
    sums = [[0, 0, 0] for _ in range(4)]
    counts = [0, 0, 0, 0]
    cost["slot_visits"] += _WINDOW
    for index, triple in enumerate(chronological):
        if triple is None:
            continue
        bin_index = index // 25
        for axis, value in enumerate(triple):
            sums[bin_index][axis] += value
            cost["axis_sum_additions"] += 1
        counts[bin_index] += 1
        cost["valid_count_additions"] += 1
    output: list[int] = []
    for bin_index, count in enumerate(counts):
        if not count:
            output.extend((0, 0, 0, 0))
            continue
        output.extend(round_div_half_away(value, count) for value in sums[bin_index])
        output.append(round_div_half_away(127 * count, 25))
        cost["integer_divisions"] += 4
    return output


def _greater(left: tuple[int, int, int], right: tuple[int, int, int], cost: dict[str, int]) -> bool:
    cost["tuple_comparisons"] += 1
    for left_value, right_value in zip(left, right):
        cost["axis_comparisons"] += 1
        if left_value != right_value:
            return left_value > right_value
    return False


def _append_sorted(chronological: list[tuple[int, int, int] | None], cost: dict[str, int]) -> list[int]:
    observed: list[tuple[int, int, int]] = []
    cost["slot_visits"] += _WINDOW
    for triple in chronological:
        if triple is not None:
            observed.append(triple)
            cost["tuple_copies"] += 1
    for index in range(1, len(observed)):
        key = observed[index]
        cost["tuple_copies"] += 1
        position = index
        while position and _greater(observed[position - 1], key, cost):
            observed[position] = observed[position - 1]
            cost["tuple_copies"] += 1
            position -= 1
        observed[position] = key
        cost["tuple_copies"] += 1

    iterator = iter(observed)
    reassigned = (next(iterator) if triple is not None else None for triple in chronological)
    return _append_temporal(reassigned, cost)


def features_from_snapshot(snapshot: bytes, family: str) -> tuple[list[int], dict[str, int]]:
    """Return frozen q18 plus one declared 16-code source-free representation."""
    if not isinstance(family, str) or family not in _FAMILIES:
        raise ValueError("family must be SUMMARY_PADDED, TEMPORAL, or SORTED")
    _, chronological = _decode(snapshot)
    output = _original18(chronological)
    cost = _empty_cost()
    if family == "SUMMARY_PADDED":
        appended = [0] * 16
    elif family == "TEMPORAL":
        appended = _append_temporal(chronological, cost)
        cost["scratch_payload_bytes"] = 112
    else:
        appended = _append_sorted(chronological, cost)
        cost["scratch_payload_bytes"] = 415
    cost["feature_stores"] = 16
    cost["serialized_state_bytes"] = _SNAPSHOT_BYTES
    return output + appended, cost


__all__ = ["features_from_snapshot"]
