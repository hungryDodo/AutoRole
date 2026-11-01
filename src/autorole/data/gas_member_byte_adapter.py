"""Row-byte projection, separate from complete-member source admission.

Only selected fields enter the digitwise parser. Logical byte traffic excludes
Python audit records, Decimal marker internals and allocator storage.
"""
from __future__ import annotations
import hashlib
import weakref
from decimal import Decimal, InvalidOperation, localcontext
import numpy as np
from .gas_ascii_member_parser import parse_ascii_member_token
from autorole.models.gas_joined_payloads import watch_array, namespace, buffer

WHITESPACE = frozenset((9, 10, 11, 12, 13, 28, 29, 30, 31, 32))
SCOPE = ('actual byte spans, selected token copies and checked i64 destination; '
         'source marker decoded text/Decimal internals, Python audit records, allocator and physical RAM excluded')


def adapt_member_row(line, *, expected_width, selected_nodes, retain_parser_records=True, capture_parser_work=False):
    """Return owned <i8[node,8] and evidence; never establish native admission.

    The borrowed original row is counted once. Token copies are released at
    last use. Scalar transfer uses a checked i64 logical value, not int storage.
    """
    if type(line) is not bytes or not 1 <= len(line) <= 8192:
        raise ValueError('member row must be bounded ASCII bytes')
    if type(expected_width) is not int or expected_width not in (91, 92):
        raise ValueError('unresolved or changed nine-board row layout')
    if type(retain_parser_records) is not bool:
        raise ValueError('retain_parser_records must be boolean')
    if type(capture_parser_work)is not bool:raise ValueError('capture_parser_work must be boolean')
    if (type(selected_nodes) is not tuple or not selected_nodes
            or any(type(n) is not int or not 0 <= n < 9 for n in selected_nodes)
            or len(set(selected_nodes)) != len(selected_nodes)):
        raise ValueError('selected nodes must be unique board indices')
    owner=namespace('adapter')
    spans = watch_array(np.empty((92, 2), dtype='<u2'),'field_spans','source_adapter')
    weak_spans = weakref.ref(spans)
    events = [dict(operation='allocate', field='field_spans_u16', bytes=368)]
    start = None
    count = 0
    # Exactly one input-byte load per iteration; no decoded field list.
    for offset, byte in enumerate(line):
        if byte > 127:
            raise ValueError('member row must be bounded ASCII bytes')
        if byte in WHITESPACE:
            if start is not None:
                if count == 92:
                    raise ValueError('unresolved or changed nine-board row layout')
                spans[count] = (start, offset)
                count += 1
                start = None
        elif start is None:
            start = offset
    if start is not None:
        if count == 92:
            raise ValueError('unresolved or changed nine-board row layout')
        spans[count] = (start, len(line))
        count += 1
    if count != expected_width:
        raise ValueError('unresolved or changed nine-board row layout')
    markers = [11+9*n for n in range(9)] if count == 92 else [10+9*n for n in range(1, 9)]
    audit = []
    marker_bytes = marker_peak = 0
    for field in markers:
        lo, hi = map(int, spans[field])
        view = memoryview(line)[lo:hi]
        token = view.tobytes()
        del view
        marker_bytes += len(token)
        marker_peak = max(marker_peak, len(token))
        with localcontext() as context:
            context.traps[InvalidOperation] = True
            try:
                good = Decimal(token.decode('ascii')) == 1
            except InvalidOperation as error:
                raise ValueError('invalid gas board marker') from error
        del token
        if not good:
            raise ValueError('gas board marker is not one')
        audit.append(dict(field=field, span=[lo, hi], audit_only=True))
    output = watch_array(np.empty((len(selected_nodes), 8), dtype='<i8'),'adapter_output')
    weak_output = weakref.ref(output)
    events.append(dict(operation='allocate', field='selected_output_i64', bytes=output.nbytes))
    starts = [12+9*n for n in range(9)] if count == 92 else [11+9*n for n in range(9)]
    selected = []
    token_bytes = 0
    peak = max(len(line)+368+marker_peak, len(line)+368+output.nbytes)
    for row, node in enumerate(selected_nodes):
        for channel in range(8):
            lo, hi = map(int, spans[starts[node]+channel])
            view = memoryview(line)[lo:hi]
            token = view.tobytes()
            del view
            buffer(owner,'allocate','selected_token',token)
            token_bytes += len(token)
            work_records=[]if capture_parser_work else None
            value, parser = parse_ascii_member_token(token, retain_record=retain_parser_records,
                                                     work_observer=work_records.append if capture_parser_work else None)
            output[row, channel] = value
            entry = dict(node=node, channel=channel, span=[lo, hi], token_bytes=len(token),
                         token_sha256=hashlib.sha256(token).hexdigest(), result=value)
            if retain_parser_records:
                entry['parser'] = parser
            if capture_parser_work:
                if len(work_records)!=1:raise RuntimeError('parser work record missing')
                entry['parser_work']=work_records[0]
            selected.append(entry)
            peak = max(peak, len(line)+368+output.nbytes+len(token)+1032)
            buffer(owner,'release','selected_token',token)
            del token, value, parser, work_records
    events.append(dict(operation='release', field='field_spans_u16', bytes=368))
    del spans
    if weak_spans() is not None or weak_output() is not output:
        raise RuntimeError('adapter array ownership differs')
    events.append(dict(operation='transfer', field='selected_output_i64', bytes=output.nbytes))
    values = 8*len(selected_nodes)
    return output, dict(
        schema='autorole.gas-member-byte-adapter.v1', source='src/autorole/data/gas_member_byte_adapter.py',
        line_hex=line.hex(), line_sha256=hashlib.sha256(line).hexdigest(), expected_width=expected_width,
        selected_nodes=list(selected_nodes), layout_audit=audit, selected=selected, events=events,
        traffic=dict(source_adapter_read_bytes=len(line)+4*len(markers)+marker_bytes,
                     source_adapter_write_bytes=4*count+marker_bytes,
                     deployment_adapter_read_bytes=4*values+token_bytes+8*values,
                     deployment_adapter_write_bytes=token_bytes+8*values,
                     parser_totals='retained_per_selected_record' if retain_parser_records else 'unknown_not_invented'),
        ownership=dict(borrowed_original_row_bytes=len(line), span_capacity_bytes=368,
                       span_initialized_bytes=4*count, transferred_output_bytes=output.nbytes,
                       weak_span_release_observed=True, output_alive_at_transfer=True,
                       token_copy_release='explicit production last use; not physical deallocation',
                       scalar_transfer='checked i64 logical value; Python int storage excluded'),
        known_peak_bytes=peak, scope=SCOPE, complete_deployment_cost=False,
        native_member_admission=False, requires_independent_legacy_admission=True)


__all__ = ['adapt_member_row']
