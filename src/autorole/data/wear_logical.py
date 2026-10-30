"""Integer-only causal acceleration frontend for the declared WEAR schema.

This module deliberately accepts selected three-axis rows only.  Subject IDs
and labels are schema/evaluator fields and cannot enter the causal state.
"""
from __future__ import annotations

import math
from numbers import Integral, Real


WEAR_DECLARED_HEADER = (
    "sbj_id", "right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z",
    "right_leg_acc_x", "right_leg_acc_y", "right_leg_acc_z",
    "left_leg_acc_x", "left_leg_acc_y", "left_leg_acc_z",
    "left_arm_acc_x", "left_arm_acc_y", "left_arm_acc_z", "label",
)
_NODES = ("right_arm", "right_leg", "left_leg", "left_arm")
_WINDOW = 100
_STATE_BYTES = 402


def validate_wear_header(header) -> None:
    """Require exactly the frozen fourteen-column declared header."""
    if tuple(header) != WEAR_DECLARED_HEADER:
        raise ValueError("WEAR header must be the strict declared 14-column header")


def select_node_axes(header, row, node: str) -> tuple[object, object, object]:
    """Select a declared body node's XYZ columns, excluding ID and label."""
    validate_wear_header(header)
    if node not in _NODES:
        raise ValueError("node must be one declared body node")
    if len(row) != len(WEAR_DECLARED_HEADER):
        raise ValueError("row must have the declared 14 columns")
    start = 1 + 3 * _NODES.index(node)
    return row[start], row[start + 1], row[start + 2]


def round_div_half_away(numerator: int, denominator: int) -> int:
    """Exact signed integer division rounded to nearest, ties away from zero."""
    if (isinstance(numerator, bool) or not isinstance(numerator, Integral) or
            isinstance(denominator, bool) or not isinstance(denominator, Integral) or denominator <= 0):
        raise ValueError("integer numerator and positive integer denominator required")
    numerator, denominator = int(numerator), int(denominator)
    magnitude = (2 * abs(numerator) + denominator) // (2 * denominator)
    return magnitude if numerator >= 0 else -magnitude


def quantize_raw_g(raw_g: Real) -> int:
    """Quantize finite acceleration in g using the frozen symmetric Q127 scale."""
    if isinstance(raw_g, bool) or not isinstance(raw_g, Real) or not math.isfinite(raw_g):
        raise ValueError("raw acceleration must be finite")
    # Clamp before multiplication so any finite host magnitude remains safe.
    bounded = max(-8.0, min(8.0, float(raw_g)))
    scaled = bounded * 127.0 / 8.0
    magnitude = math.floor(abs(scaled) + 0.5)
    code = magnitude if scaled >= 0 else -magnitude
    return max(-127, min(127, code))


class CausalAccelFrontend:
    """A 100-tick three-axis causal ring buffer with explicit logical ticks."""

    def __init__(self) -> None:
        self._codes = [[0, 0, 0] for _ in range(_WINDOW)]
        self._valid = [0] * _WINDOW
        self._next_tick = 0
        self._costs = [0] * 6
        self._clear_state()

    def _clear_state(self) -> None:
        for slot in range(_WINDOW):
            self._codes[slot][0] = self._codes[slot][1] = self._codes[slot][2] = 0
            self._valid[slot] = 0
        self._next_tick = 0
        self._costs[2] += _STATE_BYTES

    @staticmethod
    def _tick(value) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= int(value) <= 65534:
            raise ValueError("tick must be an integer in [0, 65534]")
        return int(value)

    @staticmethod
    def _codes_checked(codes) -> tuple[int, int, int]:
        try:
            values = tuple(codes)
        except TypeError as error:
            raise ValueError("three integer codes required") from error
        if len(values) != 3 or any(isinstance(value, bool) or not isinstance(value, Integral) or not -127 <= int(value) <= 127
                                   for value in values):
            raise ValueError("codes must be three integers in [-127, 127]")
        return tuple(map(int, values))

    @property
    def costs(self) -> tuple[int, int, int, int, int, int]:
        return tuple(self._costs)

    def step(self, tick, raw_codes, *, observed: bool = True, reset: bool = False) -> None:
        """Consume one logical row; a reset starts a new episode at tick zero."""
        checked_tick = self._tick(tick)
        if not isinstance(observed, bool) or not isinstance(reset, bool):
            raise ValueError("observed and reset must be booleans")
        if reset:
            if checked_tick != 0:
                raise ValueError("reset rows must have logical tick zero")
        elif checked_tick != self._next_tick:
            raise ValueError("logical ticks must be consecutive")
        checked_codes = self._codes_checked(raw_codes) if observed else None
        # All validation is above: rejected input is entirely non-mutating.
        if reset:
            self._clear_state()
        slot = self._next_tick % _WINDOW
        if observed:
            self._codes[slot][:] = checked_codes
            self._valid[slot] = 1
            self._costs[0] += 1
        else:
            self._codes[slot][:] = (0, 0, 0)
            self._valid[slot] = 0
        self._next_tick += 1
        self._costs[1] += 4

    def _observed(self):
        start = max(0, self._next_tick - _WINDOW)
        for tick in range(start, self._next_tick):
            slot = tick % _WINDOW
            if self._valid[slot]:
                yield tick, self._codes[slot]

    def features(self) -> list[int]:
        """Return the frozen 18 signed-byte features and charge logical proxies."""
        self._costs[3] += min(self._next_tick, _WINDOW)
        observed = list(self._observed())
        count = len(observed)
        if not count:
            return [0] * 15 + [0, 127, 0]
        output: list[int] = []
        for mode in range(5):
            for axis in range(3):
                values = [codes[axis] for _, codes in observed]
                if mode == 0:
                    output.append(round_div_half_away(sum(values), count))
                elif mode == 1:
                    output.append(round_div_half_away(sum(abs(value) for value in values), count))
                elif mode == 2:
                    self._costs[4] += count
                    output.append(round_div_half_away(sum(value * value for value in values), 127 * count))
                elif mode == 3:
                    output.append(round_div_half_away(max(values) - min(values), 2))
                else:
                    self._costs[5] += max(count - 1, 0)
                    output.append(round_div_half_away(sum(abs(right - left) for left, right in zip(values, values[1:])),
                                                     2 * (count - 1)) if count > 1 else 0)
        first, last = observed[0][0], observed[-1][0]
        output.extend((round_div_half_away(127 * count, _WINDOW),
                       round_div_half_away(127 * (self._next_tick - 1 - last), 99),
                       round_div_half_away(127 * (last - first), 99) if count > 1 else 0))
        return output

    def snapshot(self) -> bytes:
        """Serialize exactly next_tick, 100x3 signed codes, and 100 valid bytes."""
        body = bytearray(self._next_tick.to_bytes(2, "little"))
        for codes in self._codes:
            body.extend(value & 0xff for value in codes)
        body.extend(self._valid)
        assert len(body) == _STATE_BYTES
        return bytes(body)


__all__ = ["CausalAccelFrontend", "WEAR_DECLARED_HEADER", "quantize_raw_g", "round_div_half_away",
           "select_node_axes", "validate_wear_header"]
