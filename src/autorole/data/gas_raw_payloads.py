"""Bounded, logical payload evidence for the gas decimal parser.

This is deliberately an aggregate observer.  It records source-value surface
traffic, not CPython object layouts, Decimal/bigint internals, or physical RAM.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import struct


class RawPayloadObserver:
    """Collect one bounded aggregate record for paired native-bin parsing.

    A group is one ``(second, node)`` bin.  Parser calls may also be used
    without a group by unit tests; deployment callers must pair them with a
    sample group before asking for a record.
    """

    _OWNERSHIP_TEMPLATE = (
        "allocate_digits_logical_u8", "read_digits_logical_u8", "write_coefficient_text_ascii",
        "read_coefficient_text_ascii_into_int", "release_coefficient_text", "write_result_i64",
        "release_digits", "read_streamed_values_i64", "release_values_list",
    )

    def __init__(self):
        self._groups: dict[tuple[int, int], dict[str, object]] = {}
        self._current: dict[str, object] | None = None
        self._standalone = self._new_group(None, None)

    @staticmethod
    def _new_group(second, node):
        return {"second": second, "node": node, "samples": 0,
                "normalization": {"ascii_source_characters": 0, "owned_ascii_characters": 0,
                                  "nonascii_token_count": 0, "json_bytes": 0, "frame_bytes": 0,
                                  "known_peak_bytes": 0, "missing_width_marker": False},
                "parser_signatures": Counter(), "parser_calls": 0,
                "parsed_channel_sums_i64": [0] * 8,
                "known_parser_peak_bytes": 0,
                "normalization_histogram": Counter(),
                "declared_parser_payload_bytes": 0, "streamed_values": 0,
                "streamed_value_reads_bytes": 0, "result_i64_writes_bytes": 0,
                "result_i64_sha256": hashlib.sha256()}

    def begin_sample(self, second, node, sample_index):
        if self._current is not None:
            raise RuntimeError("raw payload sample is already active")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in (second, node, sample_index)):
            raise ValueError("raw payload group indices must be nonnegative integers")
        key = (second, node)
        group = self._groups.get(key)
        if group is None:
            group = self._new_group(second, node)
            self._groups[key] = group
        if sample_index != int(group["samples"]):
            raise ValueError("raw payload sample indices must be contiguous within a group")
        group["samples"] = int(group["samples"]) + 1
        self._current = group

    @property
    def sample_active(self):
        return self._current is not None

    def normalization(self, ascii_source_characters, owned_ascii_characters, nonascii_token_count, json_bytes, frame_bytes):
        group = self._current
        if group is None:
            raise RuntimeError("raw payload normalization requires an active sample")
        values = (ascii_source_characters, owned_ascii_characters, nonascii_token_count, json_bytes, frame_bytes)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise ValueError("raw payload normalization fields must be nonnegative integers")
        normalized = group["normalization"]
        assert isinstance(normalized, dict)
        for name, value in zip(("ascii_source_characters", "owned_ascii_characters", "nonascii_token_count", "json_bytes", "frame_bytes"), values):
            normalized[name] = int(normalized[name]) + value
        # Known ASCII traffic: source aliases plus one owned normalized string,
        # JSON and framed bytes.  Width of accepted non-ASCII storage is unknown.
        known = owned_ascii_characters + json_bytes + frame_bytes
        normalized["known_peak_bytes"] = max(int(normalized["known_peak_bytes"]), known)
        normalized["missing_width_marker"] = bool(normalized["missing_width_marker"]) or nonascii_token_count > 0
        histogram = group["normalization_histogram"]
        assert isinstance(histogram, Counter)
        histogram[values] += 1

    def parser_observation(self, *, input_type, string_codepoints, string_is_ascii, sign, digit_count, exponent,
                           coefficient_bit_length, denominator_bits_or_zero, branch, result):
        group = self._current if self._current is not None else self._standalone
        integers = (string_codepoints, sign, digit_count, exponent, coefficient_bit_length,
                    denominator_bits_or_zero, result)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integers):
            raise ValueError("raw parser observation fields must be integers")
        if sign not in (0, 1) or min(string_codepoints, digit_count, coefficient_bit_length, denominator_bits_or_zero) < 0:
            raise ValueError("raw parser observation surface is invalid")
        if not isinstance(input_type, str) or not isinstance(branch, str):
            raise ValueError("raw parser observation labels must be strings")
        if not isinstance(string_is_ascii, bool):
            raise ValueError("raw parser observation ASCII flag must be boolean")
        channel = int(group["parser_calls"]) % 8
        signature = (input_type, string_codepoints, string_is_ascii, channel, sign, digit_count, exponent,
                     coefficient_bit_length, denominator_bits_or_zero, branch)
        signatures = group["parser_signatures"]
        assert isinstance(signatures, Counter)
        signatures[signature] += 1
        group["parser_calls"] = int(group["parser_calls"]) + 1
        sums = group["parsed_channel_sums_i64"]
        assert isinstance(sums, list)
        sums[channel] += result
        parser_phase = 8 * channel + max(2 * digit_count, digit_count + 8)
        group["known_parser_peak_bytes"] = max(int(group["known_parser_peak_bytes"]), parser_phase)
        group["declared_parser_payload_bytes"] = int(group["declared_parser_payload_bytes"]) + 4 * digit_count + 16
        group["result_i64_writes_bytes"] = int(group["result_i64_writes_bytes"]) + 8
        digest = group["result_i64_sha256"]
        assert isinstance(digest, type(hashlib.sha256()))
        digest.update(struct.pack("<q", result))

    def consume_values(self, count):
        group = self._current
        if group is None:
            raise RuntimeError("raw payload values require an active sample")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("raw payload value count must be a nonnegative integer")
        group["streamed_values"] = int(group["streamed_values"]) + count
        group["streamed_value_reads_bytes"] = int(group["streamed_value_reads_bytes"]) + 8 * count

    def end_sample(self):
        if self._current is None:
            raise RuntimeError("raw payload sample is not active")
        self._current = None

    @staticmethod
    def _render_group(group):
        signatures = group["parser_signatures"]
        assert isinstance(signatures, Counter)
        rendered = []
        for signature, count in sorted(signatures.items()):
            (input_type, string_codepoints, string_is_ascii, channel, sign, digit_count, exponent,
             coefficient_bit_length, denominator_bits_or_zero, branch) = signature
            rendered.append({"input_type": input_type, "string_codepoints": string_codepoints,
                             "string_is_ascii": string_is_ascii, "channel": channel, "sign": sign, "digit_count": digit_count, "exponent": exponent,
                             "coefficient_bit_length": coefficient_bit_length,
                             "denominator_bits_or_zero": denominator_bits_or_zero,
                             "branch": branch, "count": count})
        digest = group["result_i64_sha256"]
        assert isinstance(digest, type(hashlib.sha256()))
        return {"second": group["second"], "node": group["node"], "samples": group["samples"],
                "normalization": group["normalization"], "parser_calls": group["parser_calls"],
                "parse_count": group["parser_calls"], "parsed_channel_sums_i64": group["parsed_channel_sums_i64"],
                "known_parser_peak_bytes": max(int(group["known_parser_peak_bytes"]), 64 if group["parser_calls"] else 0),
                "normalization_histogram": [
                    {"ascii_source_characters": key[0], "owned_ascii_characters": key[1],
                     "nonascii_token_count": key[2], "json_bytes": key[3], "frame_bytes": key[4], "count": count}
                    for key, count in sorted(group["normalization_histogram"].items())],
                "parser_signature_histogram": rendered,
                "declared_parser_payload_bytes": group["declared_parser_payload_bytes"],
                "result_i64_writes_bytes": group["result_i64_writes_bytes"],
                "streamed_values": group["streamed_values"],
                "streamed_value_reads_bytes": group["streamed_value_reads_bytes"],
                "result_i64_sha256": digest.hexdigest()}

    def record(self, *, mode, input_sha256, features_sha256):
        if self._current is not None:
            raise RuntimeError("raw payload record requires all samples to end")
        groups = [self._render_group(group) for _, group in sorted(self._groups.items())]
        totals = {"samples": sum(int(group["samples"]) for group in groups),
                  "parser_calls": sum(int(group["parser_calls"]) for group in groups),
                  "declared_parser_payload_bytes": sum(int(group["declared_parser_payload_bytes"]) for group in groups),
                  "result_i64_writes_bytes": sum(int(group["result_i64_writes_bytes"]) for group in groups),
                  "known_parser_peak_bytes": max((int(group["known_parser_peak_bytes"]) for group in groups), default=0),
                  "streamed_value_reads_bytes": sum(int(group["streamed_value_reads_bytes"]) for group in groups)}
        return {"schema": "autorole.gas-raw-payloads.v1", "mode": mode,
                "input_sha256": input_sha256, "features_sha256": features_sha256,
                "groups": groups, "totals": totals,
                "ownership_template": list(self._OWNERSHIP_TEMPLATE),
                "scope": {"payload": "logical source-value parser surface: digit tuple uint8 values, joined ASCII coefficient text, result i64, and streamed result reads",
                          "declared_parser_payload_per_parse": "4*digit_count + 16 bytes; known parser peak is max(8*channel + max(2*digits, digits+8), 64 final values)",
                          "normalization": "ASCII source aliases/owned strings and caller-declared JSON/frame bytes; accepted non-ASCII has missing-width marker",
                          "excludes": "Decimal and bigint internals, tuple object storage, interpreter/VM work, allocator overhead, and physical RAM",
                          "physical_memory_claim": False}}


__all__ = ["RawPayloadObserver"]
