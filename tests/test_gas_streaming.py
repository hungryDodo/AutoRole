"""Source-free causal scheduler tests for the streaming gas frontend."""
import pytest

from autorole.data.gas_frontend import quantize_ratio
from autorole.data.gas_streaming import GasStreamingFrontend


def _second(frontend, value, count=90):
    for _ in range(count): frontend.consume_sample([str(value + channel) for channel in range(8)])
    return frontend.finish_second()


def test_prestimulus_and_first_readout_use_exact_causal_four_bin_order():
    front = GasStreamingFrontend()
    prestimulus = None
    for second in range(20):
        outcome = _second(front, 100 + second)
        if outcome is not None: prestimulus = outcome
    baseline_count = 20 * 90
    baseline = [sum(90 * (100 + second + channel) for second in range(20)) for channel in range(8)]
    expected_pre = [quantize_ratio(90 * (100 + second + channel), 90, baseline[channel], baseline_count)
                    for second in range(16, 20) for channel in range(8)]
    assert prestimulus["prestimulus_tick"] == 20 and prestimulus["q32"].tolist() == expected_pre
    first = _second(front, 120)
    expected_first = [quantize_ratio(90 * (100 + second + channel), 90, baseline[channel], baseline_count)
                      for second in range(17, 21) for channel in range(8)]
    assert first["readout_tick"] == 21 and first["q32"].tolist() == expected_first


def test_early_stop_at_t21_charges_less_than_full_t80_without_future_work():
    short, full = GasStreamingFrontend(), GasStreamingFrontend()
    for second in range(21):
        _second(short, 100 + second); _second(full, 100 + second)
    for second in range(21, 80): _second(full, 100 + second)
    assert short.second == 21 and full.second == 80
    assert short.counters["samples"] == 21 * 90 < full.counters["samples"]
    assert short.counters["ratio_calls"] == 5 * 8 < full.counters["ratio_calls"]


def test_bad_second_count_and_i64_overflow_stop():
    front = GasStreamingFrontend()
    for _ in range(89): front.consume_sample(["1"] * 8)
    with pytest.raises(ValueError, match="90"):
        front.finish_second()
    front = GasStreamingFrontend()
    front.consume_sample(["9223372036854.775807"] * 8)
    with pytest.raises(OverflowError):
        front.consume_sample(["9223372036854.775807"] * 8)


def test_one_sample_traffic_tiny_scaled_values_and_raw_tail_release_are_explicit():
    front = GasStreamingFrontend()
    front.consume_sample(["0.0000001"] * 8)
    assert front.counters["buffer_reads_bytes"] == 66
    assert front.counters["buffer_writes_bytes"] == 66
    for _ in range(89): front.consume_sample(["0.0000001"] * 8)
    assert front.finish_second() is None
    state = front.state_accounting()
    assert front.counters["raw_tail_reserved_bytes"] == state["fixed_ring_capacity_bytes"]
    assert front.counters["raw_tail_occupied_bytes"] == 0
    front = GasStreamingFrontend()
    for second in range(20): _second(front, 100 + second)
    assert front.counters["raw_tail_reserved_bytes"] == front.counters["raw_tail_occupied_bytes"] == 0
    assert state["live_after_raw_tail_release_bytes"] < state["peak_declared_array_bytes"]


def test_counters_are_nonnegative_ints_and_state_is_declared_not_physical():
    front = GasStreamingFrontend(); _second(front, 100)
    assert all(isinstance(value, int) and value >= 0 for value in front.counters.values())
    state = front.state_accounting()
    assert state["array_bytes"] == sum(state["components"].values())
    assert "physical RAM" in state["excludes"]


def test_safe_large_rational_rounding_and_branch_primitives():
    from fractions import Fraction
    from autorole.data.gas_frontend import I64_MAX, _round_even_ratio
    for numerator, denominator, expected, comparisons, increment in [(1, 2, 0, 2, 0), (3, 2, 2, 2, 1),
                                                                   (-2, 3, -1, 1, 1), (I64_MAX-1, I64_MAX, 1, 1, 1)]:
        counters = {}
        assert _round_even_ratio(numerator, denominator, counters=counters) == expected
        assert counters["integer_divisions"] == 1 and counters["rounding_complement_subtracts"] == 1
        assert counters["ratio_nearest_even_branches"] == comparisons
        assert counters.get("rounding_increment_adds", 0) == increment
        assert counters.get("rounding_negates", 0) == int(numerator < 0)
    baseline = (1 << 62) - 1; delta = (I64_MAX - 1000) // 127
    for sign in (-1, 1):
        S = baseline + sign * delta; counters = {}
        assert quantize_ratio(S, 1, baseline, 1, counters=counters) == round(Fraction(127*(S-baseline), 2*baseline))
        assert counters["ratio_multiplications"] == 5 and counters["ratio_subtracts"] == 1 and counters["ratio_clamps"] == 2


def test_ordinary_policy_skips_unused_prestimulus_work_without_changing_readouts():
    import numpy as np
    ordinary, prestimulus = GasStreamingFrontend(emit_prestimulus=False), GasStreamingFrontend()
    for second in range(21):
        a, b = _second(ordinary, 100 + second), _second(prestimulus, 100 + second)
        if second == 19: assert a is None and b["prestimulus_tick"] == 20
    np.testing.assert_array_equal(a["q32"], b["q32"])
    assert ordinary.counters["ratio_calls"] == 4 * 8
    assert ordinary.counters["feature_output_writes_bytes"] == 32
    assert prestimulus.counters["ratio_calls"] == 5 * 8
