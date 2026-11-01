"""Independent replay for ``autorole.gas-byte-readout-stream.v1`` evidence.

The supplied rows are an external, already-consumed fixture.  This verifier
does not open a member, authenticate an archive, or promote source admission.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import re
import struct

from .gas_ascii_member_validation import validate_ascii_member_record
from .gas_frontend import provider_kohm_to_microkohm
from .gas_parser_work_validation import validate_parser_work
from .gas_records import _time, resistance_columns

_FIELDS = re.compile(rb"[^\x09-\x0d\x1c-\x20]+")
_WORK = ("numeric_adds", "numeric_comparisons", "nonMAC_multiplications",
         "fractional_rounding_events")


def _fail(message):
    raise ValueError("byte stream: " + message)


def _round_even(numerator, denominator):
    quotient, remainder = divmod(abs(numerator), denominator)
    twice = remainder * 2
    if twice > denominator or twice == denominator and quotient & 1:
        quotient += 1
    return quotient if numerator >= 0 else -quotient


def _code(total, count, baseline, baseline_count):
    a,b=total*baseline_count,count*baseline
    if min(count,baseline,baseline_count)<=0 or any(not -(1<<63)<=v<=(1<<63)-1 for v in(a,b,a-b,127*(a-b),2*b)):
        _fail('ratio int64 guard differs')
    ratio = Fraction(127 * (total * baseline_count - count * baseline),
                     2 * count * baseline)
    value = _round_even(ratio.numerator, ratio.denominator)
    return max(-127, min(127, value))


def _record_shape(record):
    required = {"schema", "mode", "expected_width", "selected_nodes", "consumed_bins",
                "generated_readout_rows", "readout_horizon", "sample_rows_per_selected_node",
                "original_ascii_rows_sha256", "selected_token_span_result_i64_sha256",
                "features_sha256", "per_bin_parser_histograms", "actor_row_events",
                "adapter_traffic", "per_node_frontend_counters", "parsed_array_inputs",
                "source_snapshot", "complete_deployment_cost", "native_member_admission",
                "source_admission", "scope"}
    if not isinstance(record, dict) or set(record) != required:
        _fail("schema keys differ")
    if record["schema"] != "autorole.gas-byte-readout-stream.v1": _fail("schema differs")
    if record['mode']not in{'FULL','CHEAP','BEST_STATIC','CONTEXT_ONLY','CONTEXT_ONLY_FULL','PRESTIMULUS_FULL','LOCAL_CACHE','LOCAL_EXIT','DIRECT_CONTEXT_H1','HELD_CONTEXT_H8'}:_fail('mode differs')
    if any(type(record[k])is not int for k in('consumed_bins','generated_readout_rows','readout_horizon')):_fail('clock types differ')
    if type(record["expected_width"]) is not int or record["expected_width"] not in (91, 92): _fail("width differs")
    if record["complete_deployment_cost"] is not False or record["native_member_admission"] is not False:
        _fail("unsupported claim")
    nodes = record["selected_nodes"]
    if (not isinstance(nodes, list) or not nodes or any(type(n) is not int or not 0 <= n < 9 for n in nodes)
            or len(nodes) != len(set(nodes))): _fail("selected nodes differ")
    if record["mode"] == "BEST_STATIC":
        if len(nodes) != 1: _fail("static selection differs")
    elif nodes != list(range(9)): _fail("nonstatic selection differs")
    return tuple(nodes)


def _row(second, line, width, selected, source, binding, expected, traffic):
    if type(second) is not int or not 0 <= second < 80 or type(line) is not bytes or not 1 <= len(line) <= 8192:
        _fail("external row type/bounds differ")
    try: fields = list(_FIELDS.finditer(line)); text = [m[0].decode("ascii") for m in fields]
    except UnicodeDecodeError as exc: raise ValueError("byte stream: row is not ASCII") from exc
    with localcontext() as context:
        context.traps[InvalidOperation] = True
        channels = resistance_columns(text, width)
    stamp = _time(text[0])
    if stamp.numerator // (1000 * stamp.denominator) != second: _fail("declared bin differs from row timestamp")
    source.update(struct.pack("<I", len(line))); source.update(line)
    values = [[provider_kohm_to_microkohm(token) for token in row] for row in channels]
    starts = 12 if width == 92 else 11
    markers = [11 + 9 * node for node in range(9)] if width == 92 else [10 + 9 * node for node in range(1, 9)]
    marker_bytes = sum(len(fields[index][0]) for index in markers)
    token_bytes = 0; values_count = 8 * len(selected)
    for node in selected:
        for channel in range(8):
            match = fields[starts + 9 * node + channel]; token = match[0]
            token_bytes += len(token)
            key = (node, channel, token)
            item = expected[second].get(key)
            if item is None: _fail("histogram omission or source identity differs")
            item["actual_count"] += 1
            value = values[node][channel]
            if item["parser_value_i64"] != value: _fail("histogram parser value differs")
            binding.update(struct.pack("<BBHHq", node, channel, match.start(), match.end(), value))
            binding.update(hashlib.sha256(token).digest())
    traffic["source_adapter_read_bytes"] += len(line) + 4 * len(markers) + marker_bytes
    traffic["source_adapter_write_bytes"] += 4 * width + marker_bytes
    traffic["deployment_adapter_read_bytes"] += 4 * values_count + token_bytes + 8 * values_count
    traffic["deployment_adapter_write_bytes"] += token_bytes + 8 * values_count
    return stamp, values


def _histograms(record, selected):
    bins = record["per_bin_parser_histograms"]
    if not isinstance(bins, list): _fail("histograms differ")
    expected = {}; totals = defaultdict(int); parser_rw = [0, 0]
    work_totals = defaultdict(int); preparation = defaultdict(int); compatibility = defaultdict(lambda: defaultdict(int))
    for second, item in enumerate(bins):
        if not isinstance(item, dict) or set(item) != {"second_index", "row_count", "histogram"} or item["second_index"] != second:
            _fail("histogram clock differs")
        if type(item["row_count"]) is not int or not 90 <= item["row_count"] <= 110 or not isinstance(item["histogram"], list):
            _fail("histogram row count differs")
        current = {}
        for entry in item["histogram"]:
            keys = {"token_hex", "node", "channel", "parser_value_i64", "parser_work_counts", "count", "parser_record", "work_record"}
            if not isinstance(entry, dict) or set(entry) != keys: _fail("histogram entry differs")
            try: token = bytes.fromhex(entry["token_hex"])
            except ValueError: _fail("histogram token differs")
            node, channel, count = entry["node"], entry["channel"], entry["count"]
            if type(node)is not int or node not in selected or type(channel) is not int or not 0 <= channel < 8 or type(count) is not int or count < 1:
                _fail("histogram identity differs")
            key = (node, channel, token)
            if key in current: _fail("histogram duplicate")
            parser = validate_ascii_member_record(entry["parser_record"])
            if parser['token_hex']!=entry['token_hex']or type(entry['parser_value_i64'])is not int:_fail('token/parser identity differs')
            work = validate_parser_work(entry["work_record"], parser)
            if parser["result_microkohm"] != entry["parser_value_i64"] or entry["work_record"]["counts"] != entry["parser_work_counts"]:
                _fail("histogram parser binding differs")
            current[key] = dict(entry, actual_count=0)
            parser_rw[0] += count * parser["actual"]["logical_read_bytes"]
            parser_rw[1] += count * parser["actual"]["logical_write_bytes"]
            for name in _WORK: work_totals[name] += count * work[name]
            for name, value in work["preparation_event_counts"].items(): preparation[name] += count * value
            for name, value in parser["compatibility_counts"].items(): compatibility[node][name] += count * value
            totals[node] += count
        expected[second] = current
    return expected, totals, parser_rw, dict(work_totals), dict(preparation), {str(k): dict(v) for k, v in compatibility.items()}


def _feature_digest(sums, counts, nodes, horizon, prestimulus):
    baseline_count = sum(counts[:20])
    baseline = [[sum(sums[t][node][channel] for t in range(20)) for channel in range(8)] for node in range(9)]
    if baseline_count <= 0 or any(value <= 0 for row in baseline for value in row): _fail("baseline differs")
    digest = hashlib.sha256(); readouts = 1 if horizon<=21 else 60
    starts = [19] if prestimulus else list(range(20, horizon))
    for second in starts:
        row = bytearray(9 * 32)
        for node in nodes:
            offset = node * 32
            for age, bin_index in enumerate(range(second - 3, second + 1)):
                for channel in range(8):
                    row[offset + age * 8 + channel] = _code(sums[bin_index][node][channel], counts[bin_index],
                                                              baseline[node][channel], baseline_count) & 255
        digest.update(row)
    return digest.hexdigest(), readouts


def validate_byte_stream(record, *, original_rows, legacy_frontend_record=None):
    """Replay bounded external rows and reject non-identical byte-stream evidence."""
    selected = _record_shape(record); expected, hist_totals, parser_rw, work, preparation, compatibility = _histograms(record, selected)
    try: rows = iter(original_rows)
    except TypeError as exc: raise ValueError("byte stream: original_rows must be iterable") from exc
    horizon = 20 if record["mode"] == "PRESTIMULUS_FULL" else 21 if record["mode"] in {"CONTEXT_ONLY", "CONTEXT_ONLY_FULL"} else 80
    sums = [[[0] * 8 for _ in range(9)] for _ in range(horizon)]; counts = [0] * horizon
    source = hashlib.sha256(); binding = hashlib.sha256(); previous = None
    traffic = defaultdict(int)
    row_count = 0
    for item in rows:
        if not isinstance(item, tuple) or len(item) != 2: _fail("external row tuple differs")
        second, line = item
        if type(second) is not int or not 0 <= second < horizon: _fail("external horizon differs")
        stamp, values = _row(second, line, record["expected_width"], selected, source, binding, expected, traffic)
        if previous is not None and (stamp <= previous or stamp - previous > 20): _fail("external clock differs")
        previous = stamp; counts[second] += 1; row_count += 1
        for node in range(9):
            for channel in range(8):
                sums[second][node][channel] += values[node][channel]
                if sums[second][node][channel]>(1<<63)-1:_fail('bin sum int64 guard differs')
    if any(not 90 <= count <= 110 for count in counts): _fail("source bin count differs")
    if source.hexdigest() != record["original_ascii_rows_sha256"] or binding.hexdigest() != record["selected_token_span_result_i64_sha256"]:
        _fail("source digest differs")
    if record["adapter_traffic"] != dict(traffic): _fail("adapter traffic differs")
    for second, entries in expected.items():
        if sum(entry["actual_count"] for entry in entries.values()) != counts[second] * 8 * len(selected) or any(entry["actual_count"] != entry["count"] for entry in entries.values()):
            _fail("histogram count differs")
    if len(expected) != horizon or any(hist_totals[node] != sum(counts) * 8 for node in selected): _fail("histogram node totals differ")
    feature_sha, readouts = _feature_digest(sums, counts, selected, horizon, record["mode"] == "PRESTIMULUS_FULL")
    if feature_sha != record["features_sha256"] or record["consumed_bins"] != horizon or record["generated_readout_rows"] != readouts or record["readout_horizon"] != (1 if horizon==20 else 60):
        _fail("feature/horizon differs")
    if record["source_snapshot"] != {"kind": "caller_supplied_prebinned_ascii_rows", "row_count": row_count, "readout_clock": "only bins consumed by actor requests"}:
        _fail("source snapshot differs")
    parsed_values = row_count * 8 * len(selected)
    for node in selected:
        key = str(node); rows_for_node = record["sample_rows_per_selected_node"].get(key)
        array = record["parsed_array_inputs"].get(key)
        if rows_for_node != counts or not isinstance(array, dict) or array.get("consumed_i64_values") != row_count * 8 or array.get("validation_source_read_bytes") != row_count * 64 or array.get("consumption_source_read_bytes") != row_count * 64 or array.get("consumption_is_subset_of_parsed_member_input_record") is not True:
            _fail("parsed array evidence differs")
    events = record["actor_row_events"]
    ticks = [20] if horizon==20 else [21]if horizon==21 else list(range(21, 81))
    if not isinstance(events, list) or len(events) != len(ticks) or any(not isinstance(event, dict) or event != {"tick": tick, "actor_row_bytes": 288, "selected_feature_bytes": 32 * len(selected)} for tick, event in zip(ticks, events)):
        _fail("actor transfer differs")
    if legacy_frontend_record is not None:
        if not isinstance(legacy_frontend_record, dict) or not isinstance(legacy_frontend_record.get("per_node"), dict): _fail("legacy record differs")
        for node in selected:
            key = str(node); actual = record["per_node_frontend_counters"].get(key)
            legacy = legacy_frontend_record["per_node"].get(key, {}).get("counters")
            if not isinstance(actual, dict) or not isinstance(legacy, dict) or set(actual) != set(legacy): _fail("legacy counter identity differs")
            for name, value in actual.items():
                if type(value) is not int or type(legacy[name]) is not int: _fail("legacy counter type differs")
                if value != legacy[name]-compatibility[key].get(name,0): _fail("legacy parser/nonparser counter partition differs")
        wrapper = legacy_frontend_record.get("wrapper_payload_record")
        if not isinstance(wrapper, dict) or wrapper.get("per_readout") is None or len(wrapper["per_readout"]) != readouts:
            _fail("legacy wrapper transfer differs")
    return {"parsed_values": parsed_values, "sample_rows": row_count, "parser_actual_RW": {"read_bytes": parser_rw[0], "write_bytes": parser_rw[1]},
            "numeric_adds": work.get("numeric_adds", 0), "numeric_comparisons": work.get("numeric_comparisons", 0),
            "nonMAC_multiplications": work.get("nonMAC_multiplications", 0), "requant": work.get("fractional_rounding_events", 0),
            "parser_work_totals": {"numeric": work, "preparation": preparation},
            "old_parser_contribution_byaxis": compatibility, "adapterRWsplit": record["adapter_traffic"],
            "frontend_source_read_bytes": {"validation_audit": parsed_values * 8, "consumption_deployment": parsed_values * 8},
            "complete_deployment_cost": False, "native_member_admission": False}


__all__ = ["validate_byte_stream"]
