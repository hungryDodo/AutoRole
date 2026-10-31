"""Exact source-free integer primitives for the prospective gas frontend.

These functions intentionally do not parse UCI rows.  The provider prose has
conflicting 91/92-column descriptions. Native rows must first resolve a complete
nine-board layout and its markers before resistance channels enter this frontend;
the exact-92 helper below is only one candidate-width check, not qualification.
"""
from collections import deque
from decimal import Decimal, InvalidOperation


I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
NODES = 9
CHANNELS = 8


def _i64(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not I64_MIN <= value <= I64_MAX:
        raise OverflowError(f"{name} is outside signed int64")
    return value


def _mul(a: int, b: int, name: str) -> int:
    return _i64(_i64(a, name) * _i64(b, name), name)


def _sub(a: int, b: int, name: str) -> int:
    return _i64(_i64(a, name) - _i64(b, name), name)


def _round_even_ratio(numerator: int, denominator: int) -> int:
    """Round a signed rational with positive denominator, exactly and evenly."""
    if denominator <= 0:
        raise ValueError("rational denominator must be positive")
    magnitude, remainder = divmod(abs(numerator), denominator)
    if 2 * remainder > denominator or (2 * remainder == denominator and magnitude & 1):
        magnitude += 1
    return magnitude if numerator >= 0 else -magnitude


def quantize_ratio(S: int, n: int, B: int, N: int) -> int:
    """Return the specified clipped int8 code from exact signed-int64 inputs.

    ``S,n`` are one-bin resistance sum/count and ``B,N`` are the causal
    baseline sum/count.  Every multiply/subtract in the declared formula is
    individually guarded; no wider temporary silently rescues an invalid row.
    """
    S, n, B, N = (_i64(S, "S"), _i64(n, "n"), _i64(B, "B"), _i64(N, "N"))
    if S < 0 or n <= 0 or B <= 0 or N <= 0:
        raise ValueError("S must be nonnegative and n, B, N must be positive")
    difference = _sub(_mul(S, N, "S*N"), _mul(n, B, "n*B"), "S*N-n*B")
    numerator = _mul(127, difference, "127*(S*N-n*B)")
    denominator = _mul(2, _mul(n, B, "n*B"), "2*n*B")
    rounded = _round_even_ratio(numerator, denominator)
    return max(-127, min(127, rounded))


def provider_kohm_to_microkohm(value: str | Decimal | int) -> int:
    """Parse a provider decimal kOhm token as integer micro-kOhm, ties-even.

    Float input is deliberately rejected: a binary float is not an exact
    provider decimal token.  The returned unit is 10^-6 kOhm, as frozen in the
    frontend contract, rather than an inferred physical-unit conversion.
    """
    if isinstance(value, (float, bool)):
        raise TypeError("provider resistance must be a decimal token, not float")
    try:
        parsed = Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("invalid provider decimal") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise ValueError("provider resistance must be finite and positive")
    # Decimal arithmetic uses the ambient precision.  Preserve digits beyond a
    # half tie by doing decimal scaling as integer coefficient/exponent math.
    _, digits, exponent = parsed.as_tuple()
    if len(digits) > 1024:
        raise ValueError("provider decimal exceeds the 1024-digit parser bound")
    if parsed.adjusted() + 6 > 18:
        raise OverflowError("decimal micro-kOhm is outside signed int64")
    coefficient = int("".join(map(str, digits)))
    exponent += 6
    if exponent >= 0:
        result = coefficient * 10 ** exponent
    elif -exponent > len(digits) + 1:
        result = 0
    else:
        result = _round_even_ratio(coefficient, 10 ** -exponent)
    return _i64(result, "decimal micro-kOhm")


def require_exact_92_layout(fields) -> tuple:
    """Gate a selected native row without mapping, dropping, or coercing it."""
    if len(fields) != 92:
        raise ValueError("native gas row layout is unverified unless it has exactly 92 fields")
    return tuple(fields)


class RollingFourFeatures:
    """Four causal seconds of already-validated 9-by-8 bin aggregates.

    ``push`` receives ``sums[node][channel]`` and ``counts[node][channel]``;
    baselines are supplied as equally shaped sum/count matrices.  It returns
    ``None`` until four complete causal seconds are available, then nine rows
    in oldest-second then channel order (32 codes each).
    """
    def __init__(self, baseline_sums, baseline_counts):
        self._baseline_sums = self._matrix(baseline_sums, "baseline_sums")
        self._baseline_counts = self._matrix(baseline_counts, "baseline_counts")
        self._history = deque(maxlen=4)

    @staticmethod
    def _matrix(matrix, name):
        if len(matrix) != NODES or any(len(row) != CHANNELS for row in matrix):
            raise ValueError(f"{name} must be 9 by 8")
        return tuple(tuple(_i64(value, name) for value in row) for row in matrix)

    def push(self, sums, counts):
        sums = self._matrix(sums, "sums")
        counts = self._matrix(counts, "counts")
        codes = tuple(tuple(
            quantize_ratio(sums[node][channel], counts[node][channel],
                           self._baseline_sums[node][channel], self._baseline_counts[node][channel])
            for channel in range(CHANNELS))
            for node in range(NODES))
        self._history.append(codes)
        if len(self._history) != 4:
            return None
        return tuple(tuple(code for second in self._history for code in second[node])
                     for node in range(NODES))


__all__ = [
    "CHANNELS", "NODES", "RollingFourFeatures", "provider_kohm_to_microkohm",
    "quantize_ratio", "require_exact_92_layout",
]
