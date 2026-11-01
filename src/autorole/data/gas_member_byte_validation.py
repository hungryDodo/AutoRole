"""Independent row-span, selected value and logical payload evidence replay."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import re
from decimal import InvalidOperation, localcontext

import numpy as np

from .gas_ascii_member_validation import validate_ascii_member_record
from .gas_member_byte_adapter import SCOPE
from .gas_records import resistance_columns


def _same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(right, dict):
        return set(left) == set(right) and all(_same(left[k], right[k]) for k in right)
    if isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def validate_member_row_record(record, *, expected_line, expected_width, selected_nodes, output=None):
    """Replay from independently supplied original bytes; never open a source.

    Retained parser records are mandatory here. The cheap adapter mode can be
    used for semantic integration, but cannot provide detailed parser traffic.
    """
    if (type(expected_line) is not bytes or not 1 <= len(expected_line) <= 8192
            or any(byte > 127 for byte in expected_line)):
        raise ValueError('independent member line bounds differ')
    if type(expected_width) is not int or expected_width not in (91, 92):
        raise ValueError('independent member width differs')
    if (type(selected_nodes) is not tuple or not selected_nodes
            or any(type(n) is not int or not 0 <= n < 9 for n in selected_nodes)
            or len(set(selected_nodes)) != len(selected_nodes)):
        raise ValueError('independent selected nodes differ')
    matches = list(re.finditer(rb'[^\x09-\x0d\x1c-\x20]+', expected_line))
    fields = [match[0].decode('ascii') for match in matches]
    with localcontext() as context:
        context.traps[InvalidOperation] = True
        resistance_columns(fields, expected_width)
    markers = list(range(11, 92, 9)) if expected_width == 92 else list(range(19, 91, 9))
    audit = [dict(field=i, span=[matches[i].start(), matches[i].end()], audit_only=True) for i in markers]
    retained = record.get('selected') if isinstance(record, dict) else None
    if not isinstance(retained, list) or len(retained) != 8*len(selected_nodes):
        raise ValueError('member selected evidence missing')
    selected = []
    values = []
    parser_read = parser_write = 0
    token_bytes = 0
    peak = max(len(expected_line)+368+max(len(matches[i][0]) for i in markers),
               len(expected_line)+368+64*len(selected_nodes))
    for n in selected_nodes:
        for channel in range(8):
            field = (12 if expected_width == 92 else 11)+9*n+channel
            match = matches[field]
            token = match[0]
            entry = retained[len(selected)]
            if not isinstance(entry, dict) or 'parser' not in entry:
                raise ValueError('member parser evidence missing')
            parsed = validate_ascii_member_record(entry['parser'])
            if parsed['error'] is not None or parsed['token_hex'] != token.hex():
                raise ValueError('member parser token/outcome differs')
            value = parsed['result_microkohm']
            values.append(value)
            selected.append(dict(node=n, channel=channel, span=[match.start(), match.end()],
                                 token_sha256=hashlib.sha256(token).hexdigest(), token_bytes=len(token),
                                 result=value, parser=parsed))
            parser_read += parsed['actual']['logical_read_bytes']
            parser_write += parsed['actual']['logical_write_bytes']
            token_bytes += len(token)
            peak = max(peak, len(expected_line)+368+64*len(selected_nodes)+len(token)+1032)
    count = 8*len(selected_nodes)
    marker_bytes = sum(len(matches[i][0]) for i in markers)
    expected = dict(
        schema='autorole.gas-member-byte-adapter.v1', source='src/autorole/data/gas_member_byte_adapter.py',
        line_hex=expected_line.hex(), line_sha256=hashlib.sha256(expected_line).hexdigest(),
        expected_width=expected_width, selected_nodes=list(selected_nodes), layout_audit=audit,
        selected=selected,
        events=[dict(operation='allocate', field='field_spans_u16', bytes=368),
                dict(operation='allocate', field='selected_output_i64', bytes=8*count),
                dict(operation='release', field='field_spans_u16', bytes=368),
                dict(operation='transfer', field='selected_output_i64', bytes=8*count)],
        traffic=dict(source_adapter_read_bytes=len(expected_line)+4*len(markers)+marker_bytes,
                     source_adapter_write_bytes=4*expected_width+marker_bytes,
                     deployment_adapter_read_bytes=4*count+token_bytes+8*count,
                     deployment_adapter_write_bytes=token_bytes+8*count,
                     parser_totals='retained_per_selected_record'),
        ownership=dict(borrowed_original_row_bytes=len(expected_line), span_capacity_bytes=368,
                       span_initialized_bytes=4*expected_width, transferred_output_bytes=8*count,
                       weak_span_release_observed=True, output_alive_at_transfer=True,
                       token_copy_release='explicit production last use; not physical deallocation',
                       scalar_transfer='checked i64 logical value; Python int storage excluded'),
        known_peak_bytes=peak, scope=SCOPE, complete_deployment_cost=False,
        native_member_admission=False, requires_independent_legacy_admission=True)
    if not _same(record, expected):
        raise ValueError('member row binding, lifetime or traffic does not replay')
    if output is not None and (not isinstance(output, np.ndarray) or output.dtype != np.dtype('<i8')
                               or output.shape != (len(selected_nodes), 8) or output.ravel().tolist() != values):
        raise ValueError('member destination values differ')
    return dict(values=values, parser_read_bytes=parser_read, parser_write_bytes=parser_write,
                adapter_traffic=deepcopy(expected['traffic']), known_peak_bytes=peak,
                comparator='exact_equal', units='logical_payload_bytes', complete_deployment_cost=False,
                native_member_admission=False)


__all__ = ['validate_member_row_record']
