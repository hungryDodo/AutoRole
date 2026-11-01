"""Independent audit replay for finite validation-payload observations.

This module deliberately does not use ``gas_validation_payloads.execute`` or
``_value``: it decodes the wire snapshots and dispatches the small NumPy
operation vocabulary itself.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping

import numpy as np


_SCHEMA = 'autorole.gas-validation-payloads.v1'
_SCOPE = ('finite named validation array operations; logical ndarray operand bytes and owned/base capacity; '
          'scalar values are not array allocations; audit snapshots, opaque Python inputs, allocator and physical RAM excluded')
_OPS = {'equal': np.equal, 'greater': np.greater, 'less': np.less,
        'less_equal': np.less_equal, 'logical_or': np.logical_or,
        'isfinite': np.isfinite, 'absolute': np.absolute, 'sum': np.sum,
        'add': np.add, 'multiply': np.multiply, 'any': np.any, 'all': np.all}
_TEMPLATES = {
 'kernel_input_validation': ('asarray','equal','any'),
 'full_input_validation': ('asarray','equal','any'),
 'current_row_validation': ('asarray','equal','any'),
 'prestimulus_row_validation': ('asarray','equal','any'),
 'receiver_scale_validation': ('asarray','isfinite','all','less_equal','any'),
 'receiver_probability_validation': ('asarray','isfinite','all','less','greater','logical_or','any'),
 'affine_model_validation': ('asarray','asarray','equal','any','astype','absolute','astype','absolute','sum','multiply','add','greater','any'),
 'gate_model_validation': ('asarray','less','any','greater','any','astype','astype','equal','any','astype','absolute','sum'),
 'mlp_model_validation': ('asarray','asarray','asarray','asarray','equal','any','equal','any','astype','absolute','astype','absolute','sum','multiply','add','astype','absolute','astype','absolute','sum','multiply','add','greater','any','greater','any','multiply','add','greater','any'),
}
# Names are part of the audit ABI: they distinguish otherwise identical
# primitive calls in the overflow-bound calculations above.
_NAMES = {
 'kernel_input_validation': ('codes','codes_minus128','codes_any'),
 'full_input_validation': ('codes','codes_minus128','codes_any'),
 'current_row_validation': ('codes','codes_minus128','codes_any'),
 'prestimulus_row_validation': ('codes','codes_minus128','codes_any'),
 'receiver_scale_validation': ('scales','finite','finite_all','nonpositive','nonpositive_any'),
 'receiver_probability_validation': ('probabilities','finite','finite_all','range_low','range_high','range_or','range_any'),
 'affine_model_validation': ('weights','bias','weights_minus128','weights_any','bias_i64','bias_abs','weights_i64','weights_abs','weights_sum','weights_scaled','bounds','bounds_greater','bounds_over'),
 'gate_model_validation': ('weights_raw','weights_low','weights_low_any','weights_high','weights_high_any','weights_i64','weights_i8','weights_minus128','weights_any','bound_weights_i64','weights_abs','weights_sum'),
 'mlp_model_validation': ('w1','b1','w2','b2','w1_minus128','w1_any','w2_minus128','w2_any','b1_i64','b1_abs','w1_i64','w1_abs','w1_sum','w1_scaled','layer1_bound','b2_i64','b2_abs','w2_i64','w2_abs','w2_sum','w2_scaled','layer2_bound','layer1_greater','layer1_over','layer2_greater','layer2_over','product_mul','product_add','product_greater','product_over'),
}


def _fail(message):
    raise ValueError('invalid validation payload record: ' + message)


def _exact(value, kind, label):
    if type(value) is not kind:
        _fail(label)
    return value


def _dtype(value):
    if type(value) is not str:
        _fail('dtype')
    try:
        return np.dtype(value)
    except TypeError:
        _fail('dtype')


def _shape(value):
    if type(value) is not list or any(type(x) is not int or x < 0 for x in value):
        _fail('shape')
    return tuple(value)


def _decode(value):
    if not isinstance(value, Mapping) or type(value.get('kind')) is not str:
        _fail('snapshot')
    kind = value['kind']
    if kind == 'array':
        dt, shape = _dtype(value.get('dtype')), _shape(value.get('shape'))
        if dt.hasobject or type(value.get('hex')) is not str or type(value.get('sha256')) is not str or type(value.get('bytes')) is not int:
            _fail('array snapshot')
        try: raw = bytes.fromhex(value['hex'])
        except ValueError: _fail('array hex')
        size = math.prod(shape) * dt.itemsize
        if size > 1048576 or value['bytes'] != size or len(raw) != size or hashlib.sha256(raw).hexdigest() != value['sha256']:
            _fail('array bytes')
        return np.frombuffer(raw, dtype=dt).copy().reshape(shape)
    if kind == 'numpy_scalar':
        dt = _dtype(value.get('dtype'))
        if dt.hasobject or type(value.get('hex')) is not str: _fail('numpy scalar')
        try: raw = bytes.fromhex(value['hex'])
        except ValueError: _fail('numpy scalar hex')
        if len(raw) != dt.itemsize: _fail('numpy scalar bytes')
        return np.frombuffer(raw, dtype=dt, count=1)[0]
    if kind == 'python_scalar':
        typ, raw = value.get('type'), value.get('value')
        if typ == 'float' and type(raw) is str:
            try: return float.fromhex(raw)
            except ValueError: _fail('float hex')
        if typ == 'bool' and type(raw) is bool: return raw
        if typ == 'int' and type(raw) is int and not isinstance(raw, bool): return raw
        if typ == 'str' and type(raw) is str: return raw
        if typ == 'NoneType' and raw is None: return None
        _fail('python scalar')
    if kind == 'python_sequence':
        seqtype, values = value.get('type'), value.get('values')
        if seqtype not in ('list', 'tuple') or type(values) is not list: _fail('sequence')
        decoded = [_decode(item) for item in values]
        if any(item is _Opaque for item in decoded):return _Opaque
        return tuple(decoded) if seqtype == 'tuple' else decoded
    if kind == 'opaque_array':
        if _dtype(value.get('dtype')).hasobject is False and (type(value.get('bytes')) is not int or value['bytes'] <= 1048576):
            _fail('opaque array')
        _shape(value.get('shape'))
        return _Opaque
    if kind == 'opaque':
        if type(value.get('type')) is not str: _fail('opaque')
        return _Opaque
    _fail('snapshot kind')


class _OpaqueType: pass
_Opaque = _OpaqueType()


def _same(snapshot, actual):
    """Compare a result to an encoded snapshot without observer helpers."""
    if snapshot.get('kind') in ('opaque', 'opaque_array'):
        return False
    expected = _decode(snapshot)
    if isinstance(expected, np.ndarray):
        return isinstance(actual, np.ndarray) and expected.dtype == actual.dtype and expected.shape == actual.shape and expected.tobytes() == actual.tobytes()
    if isinstance(expected, np.generic):
        return isinstance(actual, np.generic) and expected.dtype == actual.dtype and expected.tobytes() == actual.tobytes()
    return type(expected) is type(actual) and expected == actual


def _call(op, args, kwargs):
    if op == 'asarray': return np.asarray(*args, **kwargs)
    if op == 'astype': return args[0].astype(**kwargs)
    if op not in _OPS: _fail('operation')
    return _OPS[op](*args, **kwargs)


def _kwargs(value):
    if not isinstance(value, Mapping) or any(type(k) is not str for k in value): _fail('kwargs')
    result = dict(value)
    if 'dtype' in result: result['dtype'] = _dtype(result['dtype'])
    return result


def _storage(record, descriptors, event_count):
    events = record.get('storage_events')
    if type(events) is not list: _fail('storage events')
    observed, released, last, capacity, live, release_points = {}, set(), -1, {}, {}, {}
    peak = owned_peak = 0
    for event_index, event in enumerate(events):
        if not isinstance(event, Mapping) or event.get('operation') not in ('observe_storage', 'weak_release'):
            _fail('storage event')
        if set(event)!={'operation','point','token','bytes','ownership'}:
            _fail('storage event schema')
        point, token, size, ownership = event.get('point'), event.get('token'), event.get('bytes'), event.get('ownership')
        if type(point) is not int or not last <= point <= event_count or type(token) is not int or token < 0 or type(size) is not int or size < 0 or ownership not in ('borrowed','produced'):
            _fail('storage event fields')
        last = point
        if event['operation'] == 'observe_storage':
            if token in observed or token != event_index: _fail('duplicate or noncanonical storage token')
            observed[token] = event; capacity[token] = size; live[token] = event
        else:
            if token not in observed or token in released: _fail('storage release')
            if size!=observed[token]['bytes']or ownership!=observed[token]['ownership']:
                _fail('storage release identity')
            release_points[token]=point
            released.add(token); live.pop(token)
        peak = max(peak, sum(item['bytes'] for item in live.values()))
        owned_peak = max(owned_peak, sum(item['bytes'] for item in live.values() if item['ownership'] == 'produced'))
    for item, point in descriptors:
        token = item.get('storage_token')
        if type(token) is not int or token not in capacity or capacity[token] < item['bytes']or observed[token]['point']>point:
            _fail('storage descriptor ownership/capacity')
        if token in release_points and release_points[token]<=point:
            _fail('storage used after release')
    expected_live = [dict(token=item['token'], bytes=item['bytes'], ownership=item['ownership']) for item in live.values()]
    if not _strict_equal(record.get('live_storage'),expected_live) or record.get('peak_observed_storage_bytes') != peak or record.get('peak_produced_storage_bytes') != owned_peak:
        _fail('storage lifetime totals')
    return len(observed), len(released)


def validate_validation_payloads(record, *, expected_site_counts=None):
    """Replay one finite payload record and return bounded audit coverage.

    ``expected_site_counts`` is optional because standalone observations do not
    establish actor/root call counts.  Supplying it makes those claims strict.
    """
    required = {'schema', 'scope', 'calls', 'storage_events', 'site_counts', 'logical_read_bytes', 'logical_write_bytes',
                'peak_observed_storage_bytes', 'peak_produced_storage_bytes', 'live_storage', 'complete_deployment_cost',
                'existing_copy_and_probability_scale_traffic_recharged'}
    if not isinstance(record, Mapping) or set(record) != required or record.get('schema') != _SCHEMA or record.get('scope') != _SCOPE:
        _fail('schema')
    if type(record.get('calls')) is not list or type(record.get('site_counts')) is not dict: _fail('calls')
    if (any(type(site) is not str or type(count) is not int or count < 0 for site, count in record['site_counts'].items())
            or any(type(record[key]) is not int or record[key] < 0 for key in ('logical_read_bytes', 'logical_write_bytes', 'peak_observed_storage_bytes', 'peak_produced_storage_bytes'))
            or type(record['live_storage']) is not list or record['complete_deployment_cost'] is not False
            or record['existing_copy_and_probability_scale_traffic_recharged']is not False):
        _fail('record types')
    descriptors, reads, writes, replayed, residuals, computed_counts = [], 0, 0, 0, [], {}
    point=0
    for ordinal, call in enumerate(record['calls']):
        if (not isinstance(call, Mapping)or set(call)!={'ordinal','site','events','outcome','error'}
                or type(call.get('ordinal'))is not int or call.get('ordinal') != ordinal or type(call.get('site')) is not str or call['site'] not in _TEMPLATES):
            _fail('call')
        events, template = call.get('events'), _TEMPLATES[call['site']]
        if type(events) is not list or call.get('outcome') not in ('returned','raised') or 'error' not in call: _fail('call events')
        if call['outcome'] == 'returned' and call['error'] is not None: _fail('returned error')
        if call['outcome'] == 'raised' and (not isinstance(call['error'], Mapping) or type(call['error'].get('type')) is not str or type(call['error'].get('message')) is not str): _fail('raised error')
        ops, names = [], []
        for index, event in enumerate(events):
            if (not isinstance(event, Mapping)or set(event)!={'ordinal','name','op','operands','kwargs','result','logical_read_bytes','logical_write_bytes','result_aliases_operand'}
                    or type(event.get('ordinal'))is not int or event.get('ordinal') != index or type(event.get('name')) is not str or event.get('op') not in (set(_OPS) | {'asarray','astype'})):
                _fail('event')
            operands = event.get('operands'); result = event.get('result')
            if type(operands) is not list or not isinstance(result, Mapping): _fail('event snapshots')
            if type(event.get('logical_read_bytes')) is not int or type(event.get('logical_write_bytes')) is not int or event['logical_read_bytes'] < 0 or event['logical_write_bytes'] < 0 or type(event.get('result_aliases_operand')) is not bool:
                _fail('event accounting')
            for snapshot in operands + [result]:
                if snapshot.get('kind') in ('array', 'opaque_array'): descriptors.append((snapshot,point))
            args = [_decode(item) for item in operands]
            actual = _Opaque if any(arg is _Opaque for arg in args) else _call(event['op'], args, _kwargs(event.get('kwargs')))
            if actual is _Opaque or not _same(result, actual):
                if actual is _Opaque: residuals.append('opaque snapshot: '+call['site'])
                else: _fail('replay result')
            else:
                replayed += 1
                alias = isinstance(actual, np.ndarray) and any(isinstance(arg, np.ndarray) and np.shares_memory(actual, arg) for arg in args)
                if alias != event['result_aliases_operand']: _fail('alias result')
                if alias and result['storage_token']not in [v['storage_token']for v in operands if v['kind']=='array']:
                    _fail('alias storage token')
                expected_read = 0 if alias and event['op'] in ('asarray', 'astype') else sum(arg.nbytes for arg in args if isinstance(arg, np.ndarray))
                expected_write = actual.nbytes if isinstance(actual, np.ndarray) and not alias else 0
                if event['logical_read_bytes'] != expected_read or event['logical_write_bytes'] != expected_write: _fail('logical byte accounting')
            reads += event['logical_read_bytes']; writes += event['logical_write_bytes']; ops.append(event['op']); names.append(event['name'])
            point+=1
        if (tuple(ops) != template[:len(ops)] or tuple(names) != _NAMES[call['site']][:len(names)]
                or call['outcome'] == 'returned' and (tuple(ops) != template or tuple(names) != _NAMES[call['site']])):
            _fail('operation template')
        computed_counts[call['site']] = computed_counts.get(call['site'], 0) + 1
    if record['site_counts'] != computed_counts: _fail('site counts')
    if expected_site_counts is not None:
        if not isinstance(expected_site_counts, Mapping) or any(type(k) is not str or type(v) is not int or v < 0 for k,v in expected_site_counts.items()) or dict(expected_site_counts) != computed_counts:
            _fail('expected site counts')
    if record.get('logical_read_bytes') != reads or record.get('logical_write_bytes') != writes: _fail('record byte totals')
    observed, released = _storage(record, descriptors, point)
    if record.get('complete_deployment_cost') is not False: _fail('deployment cost claim')
    return {'calls': len(record['calls']), 'events_replayed': replayed, 'residuals': residuals,
            'logical_read_bytes': reads, 'logical_write_bytes': writes,
            'storage_tokens_observed': observed, 'storage_tokens_released': released,
            'complete_deployment_cost': False}


__all__ = ['validate_validation_payloads']


def _strict_equal(left,right):
    if type(left)is not type(right):return False
    if isinstance(right,dict):return set(left)==set(right)and all(_strict_equal(left[k],right[k])for k in right)
    if isinstance(right,list):return len(left)==len(right)and all(_strict_equal(a,b)for a,b in zip(left,right))
    return left==right
