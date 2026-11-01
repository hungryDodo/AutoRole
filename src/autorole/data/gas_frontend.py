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


def _count(counters, name, amount=1):
    """Optionally retain one documented logical primitive counter."""
    if counters is None:
        return
    if not isinstance(counters, dict) or isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
        raise ValueError("counters must be a mutable mapping of nonnegative integer counts")
    old = counters.get(name, 0)
    if isinstance(old, bool) or not isinstance(old, int) or old < 0:
        raise ValueError("counter values must be nonnegative integers")
    counters[name] = old + amount


def _i64(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not I64_MIN <= value <= I64_MAX:
        raise OverflowError(f"{name} is outside signed int64")
    return value


def _mul(a: int, b: int, name: str) -> int:
    return _i64(_i64(a, name) * _i64(b, name), name)


def _sub(a: int, b: int, name: str) -> int:
    return _i64(_i64(a, name) - _i64(b, name), name)


def _round_even_ratio(numerator: int, denominator: int, *, counters=None) -> int:
    """Round a signed rational with positive denominator, exactly and evenly."""
    if denominator <= 0:
        raise ValueError("rational denominator must be positive")
    magnitude, remainder = divmod(abs(numerator), denominator)
    _count(counters, "integer_divisions")
    _count(counters, "ratio_rounding_half_checks")
    # ``2*remainder`` can exceed signed int64 even when both inputs are valid.
    # Compare against its complement instead, matching the C kernel.
    complement = denominator - remainder
    _count(counters, "rounding_complement_subtracts")
    _count(counters, "ratio_nearest_even_branches")
    above = remainder > complement
    equal = False
    if not above:
        _count(counters, "ratio_nearest_even_branches")
        equal = remainder == complement
        if equal: _count(counters, "rounding_parity_checks")
    if above or (equal and magnitude & 1):
        magnitude += 1
        _count(counters, "rounding_increment_adds")
    _count(counters, "rounding_sign_comparisons")
    if numerator < 0: _count(counters, "rounding_negates")
    return magnitude if numerator >= 0 else -magnitude


def quantize_ratio(S: int, n: int, B: int, N: int, *, counters=None) -> int:
    """Return the specified clipped int8 code from exact signed-int64 inputs.

    ``S,n`` are one-bin resistance sum/count and ``B,N`` are the causal
    baseline sum/count.  Every multiply/subtract in the declared formula is
    individually guarded; no wider temporary silently rescues an invalid row.
    """
    S, n, B, N = (_i64(S, "S"), _i64(n, "n"), _i64(B, "B"), _i64(N, "N"))
    _count(counters, "ratio_calls")
    if S < 0 or n <= 0 or B <= 0 or N <= 0:
        raise ValueError("S must be nonnegative and n, B, N must be positive")
    difference = _sub(_mul(S, N, "S*N"), _mul(n, B, "n*B"), "S*N-n*B")
    numerator = _mul(127, difference, "127*(S*N-n*B)")
    denominator = _mul(2, _mul(n, B, "n*B"), "2*n*B")
    _count(counters, "ratio_multiplications", 5)
    _count(counters, "ratio_subtracts")
    _count(counters, "ratio_clamps", 2)
    rounded = _round_even_ratio(numerator, denominator, counters=counters)
    return max(-127, min(127, rounded))


def provider_kohm_to_microkohm(value: str | Decimal | int, *, counters=None, payload_observer=None) -> int:
    """Parse a provider decimal kOhm token as integer micro-kOhm, ties-even.

    Float input is deliberately rejected: a binary float is not an exact
    provider decimal token.  The returned unit is 10^-6 kOhm, as frozen in the
    frontend contract, rather than an inferred physical-unit conversion.
    """
    if isinstance(value, (float, bool)):
        raise TypeError("provider resistance must be a decimal token, not float")
    _count(counters, "decimal_parse_calls")
    try:
        parsed = Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError("invalid provider decimal") from exc
    if not parsed.is_finite() or parsed <= 0:
        raise ValueError("provider resistance must be finite and positive")
    # Decimal arithmetic uses the ambient precision.  Preserve digits beyond a
    # half tie by doing decimal scaling as integer coefficient/exponent math.
    sign, digits, exponent = parsed.as_tuple()
    _count(counters, "decimal_digits", len(digits))
    if len(digits) > 1024:
        raise ValueError("provider decimal exceeds the 1024-digit parser bound")
    if parsed.adjusted() + 6 > 18:
        raise OverflowError("decimal micro-kOhm is outside signed int64")
    if payload_observer is None:
        coefficient = int("".join(map(str, digits)))
    else:
        # The observer path makes this source-value surface explicit.  It does
        # not claim storage for the Python tuple, Decimal, or bigint objects.
        coefficient_text = "".join(map(str, digits))
        coefficient = int(coefficient_text)
        del coefficient_text
    if payload_observer is not None:
        source_exponent = exponent
    exponent += 6
    if payload_observer is not None:
        denominator_bits_or_zero = 0
    if exponent >= 0:
        if payload_observer is not None:
            branch = "nonnegative_scale"
        _count(counters, "decimal_scale_nonnegative_branches")
        result = coefficient * 10 ** exponent
    elif -exponent > len(digits) + 1:
        if payload_observer is not None:
            branch = "tiny_scale"
        _count(counters, "decimal_scale_tiny_branches")
        result = 0
    else:
        if payload_observer is not None:
            branch = "fractional_scale"
        _count(counters, "decimal_scale_fractional_branches")
        if payload_observer is None:
            result = _round_even_ratio(coefficient, 10 ** -exponent, counters=counters)
        else:
            denominator = 10 ** -exponent
            denominator_bits_or_zero = denominator.bit_length()
            result = _round_even_ratio(coefficient, denominator, counters=counters)
    result = _i64(result, "decimal micro-kOhm")
    if payload_observer is not None:
        input_type = type(value).__name__
        string_codepoints = str.__len__(value) if isinstance(value, str) else 0
        string_is_ascii = str.isascii(value) if isinstance(value, str) else False
        payload_observer.parser_observation(
            input_type=input_type, string_codepoints=string_codepoints, string_is_ascii=string_is_ascii, sign=sign,
            digit_count=len(digits), exponent=source_exponent,
            coefficient_bit_length=coefficient.bit_length(),
            denominator_bits_or_zero=denominator_bits_or_zero, branch=branch, result=result)
        del digits
    return result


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
