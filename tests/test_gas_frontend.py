"""Source-free contract tests for the exact gas rational frontend."""
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess

import pytest

from autorole.data.gas_frontend import (
    RollingFourFeatures, provider_kohm_to_microkohm, quantize_ratio, require_exact_92_layout,
)


def _oracle(S, n, B, N):
    value = Fraction(127 * (S * N - n * B), 2 * n * B)
    return max(-127, min(127, round(value)))


@pytest.mark.parametrize("row", [(127, 1, 127, 1), (128, 1, 127, 1), (126, 1, 127, 1),
                                   (130, 1, 127, 1), (124, 1, 127, 1), (1000, 1, 1, 1)])
def test_quantize_ratio_matches_fraction_oracle_and_ties_even(row):
    assert quantize_ratio(*row) == _oracle(*row)


def test_equal_means_and_native_layout_gate():
    assert quantize_ratio(27, 3, 45, 5) == 0
    assert require_exact_92_layout(range(92)) == tuple(range(92))
    with pytest.raises(ValueError, match="92"):
        require_exact_92_layout(range(91))


def test_decimal_parser_is_exact_ties_even_and_rejects_float_or_overflow():
    assert provider_kohm_to_microkohm("0.0000005") == 0
    assert provider_kohm_to_microkohm(Decimal("0.0000015")) == 2
    with pytest.raises(TypeError):
        provider_kohm_to_microkohm(0.1)
    with pytest.raises(OverflowError):
        provider_kohm_to_microkohm("9223372036854.775808")


def test_overflow_is_a_stop_not_a_wider_intermediate_rescue():
    with pytest.raises(OverflowError):
        quantize_ratio((1 << 63) - 1, 2, 1, 1)


def test_decimal_digits_beyond_context_precision_cannot_change_half_tie():
    assert provider_kohm_to_microkohm("1.0000005000000000000000000000000001") == 1000001
    assert provider_kohm_to_microkohm("1.0000004999999999999999999999999999") == 1000000


def test_boolean_counts_are_not_physical_sample_counts():
    with pytest.raises((ValueError, TypeError, OverflowError)):
        quantize_ratio(1, True, 1, 1)


def test_ratio_counter_primitives_cover_ties_negative_and_large_valid_i64_rounding():
    counters = {}
    assert quantize_ratio(128, 1, 127, 1, counters=counters) == 0
    assert quantize_ratio(126, 1, 127, 1, counters=counters) == 0
    denominator = 2 * ((1 << 62) - 1)
    difference = (denominator - 1) // 127
    assert quantize_ratio(((1 << 62) - 1) + difference, 1, (1 << 62) - 1, 1, counters=counters) == 1
    assert counters["ratio_calls"] == 3 and counters["ratio_multiplications"] == 15
    assert counters["ratio_subtracts"] == 3 and counters["ratio_clamps"] == 6
    assert counters["ratio_nearest_even_branches"] == 5  # two ties pay2 each; above-half short-circuits after1


def test_tiny_positive_provider_token_can_round_to_zero_microkohm():
    assert provider_kohm_to_microkohm("0.0000001") == 0


def test_red_fixture_naive_parenthesization_would_fail():
    row = (1, 2, 1, 1)
    naive = 127 * ((row[0] * row[3]) // row[1] - row[2]) // (2 * row[2])
    assert naive != _oracle(*row)
    assert quantize_ratio(*row) == _oracle(*row)


def test_rolling_four_is_oldest_second_then_channel():
    baseline = [[10] * 8 for _ in range(9)]
    front = RollingFourFeatures(baseline, [[1] * 8 for _ in range(9)])
    for second in range(4):
        output = front.push([[10 + second] * 8 for _ in range(9)], [[1] * 8 for _ in range(9)])
    assert output[0] == tuple(_oracle(10 + second, 1, 10, 1)
                              for second in range(4) for _channel in range(8))


def test_c_cli_matches_independent_fraction_fixtures(tmp_path):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("no C compiler")
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "gas_frontend"
    subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
                    str(root / "src/autorole/data/gas_frontend.c"), "-o", str(binary)], check=True)
    rows = [(127, 1, 127, 1), (130, 1, 127, 1), (1, 2, 1, 1), (1000, 1, 1, 1), (27, 3, 45, 5)]
    baseline = (1 << 62) - 1; delta = ((1 << 63) - 1 - 1000) // 127
    rows += [(baseline + sign * delta, 1, baseline, 1) for sign in (-1, 1)]
    payload = "".join("%d %d %d %d\n" % row for row in rows)
    got = subprocess.run([str(binary)], input=payload, text=True, capture_output=True, check=True).stdout.splitlines()
    assert [int(item) for item in got] == [_oracle(*row) for row in rows]
