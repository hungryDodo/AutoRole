"""Aggregate raw-parser evidence remains bounded and source-value scoped."""
from decimal import Decimal

import pytest

from autorole.data.gas_frontend import provider_kohm_to_microkohm
from autorole.data.gas_raw_payloads import RawPayloadObserver
from autorole.data.gas_streaming import GasStreamingFrontend


def _record(tokens):
    observer = RawPayloadObserver()
    observer.begin_sample(0, 3, 0)
    observer.normalization(8, 0, 0, 39, 40)
    frontend = GasStreamingFrontend(raw_observer=observer)
    frontend.consume_sample(tokens)
    observer.end_sample()
    return observer.record(mode="BEST_STATIC", input_sha256="a" * 64, features_sha256="b" * 64)


def test_one_group_aggregates_eight_parser_results_and_streamed_sums():
    record = _record(["1"] * 8)
    group = record["groups"][0]
    assert group["parse_count"] == 8
    assert group["parsed_channel_sums_i64"] == [1_000_000] * 8
    assert group["streamed_values"] == 8
    assert group["streamed_value_reads_bytes"] == 64
    assert group["result_i64_writes_bytes"] == 64
    assert group["declared_parser_payload_bytes"] == 8 * (4 + 16)
    assert group["normalization"]["known_peak_bytes"] == 79
    assert group["normalization_histogram"][0]["count"] == 1


@pytest.mark.parametrize("token, expected", [
    ("0.0000005", 0), (Decimal("0.0000015"), 2), (1, 1_000_000),
    ((0, (1, 5), -7), 2), ("1" + "0" * 1023 + "e-2000", 0), ("١.٥", 1_500_000),
])
def test_parser_observer_retains_parser_results_for_supported_inputs(token, expected):
    assert provider_kohm_to_microkohm(token, payload_observer=RawPayloadObserver()) == expected


def test_ties_tiny_and_invalid_error_order_match_unobserved_parser():
    for token in ("0.0000005", "0.0000001", "1.0000005000000000000000000000000001"):
        assert provider_kohm_to_microkohm(token) == provider_kohm_to_microkohm(token, payload_observer=RawPayloadObserver())
    for token, error in ((0.1, TypeError), (True, TypeError), ("NaN", ValueError),
                         ("1" + "0" * 1024 + "e-2000", ValueError)):
        with pytest.raises(error): provider_kohm_to_microkohm(token)
        with pytest.raises(error): provider_kohm_to_microkohm(token, payload_observer=RawPayloadObserver())
    for token in ("1" + "0" * 1023 + "e-2000", "1.0000005"):
        plain, observed = {}, {}
        assert provider_kohm_to_microkohm(token, counters=plain) == provider_kohm_to_microkohm(
            token, counters=observed, payload_observer=RawPayloadObserver())
        assert plain == observed


def test_str_subclass_metadata_uses_base_operations_and_histogram_is_bounded():
    class StrangeString(str):
        def __len__(self): raise AssertionError("subclass len")
        def isascii(self): raise AssertionError("subclass isascii")
    observer = RawPayloadObserver()
    for index in range(2):
        observer.begin_sample(1, 2, index)
        observer.normalization(1, 1, 0, 1, 1)
        GasStreamingFrontend(raw_observer=observer).consume_sample([StrangeString("1")] * 8)
        observer.end_sample()
    group = observer.record(mode="m", input_sha256="x", features_sha256="y")["groups"][0]
    assert len(group["parser_signature_histogram"]) == 8
    assert [entry["count"] for entry in group["parser_signature_histogram"]] == [2] * 8


def test_group_indices_are_contiguous():
    observer = RawPayloadObserver()
    with pytest.raises(ValueError, match="contiguous"):
        observer.begin_sample(0, 0, 1)
