"""Optional actual array dataflow at a finite set of host validation sites.

Bytes are logical operand payloads, not physical NumPy loads or RAM. Weak
storage witnesses follow returned arrays into callers. Audit snapshots never
retain production arrays. Scalars are values, never invented heap arrays.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import weakref

import numpy as np

_CURRENT = ContextVar('gas_validation_payload_observer', default=None)
_UFUNCS = {name: getattr(np, name) for name in (
    'equal', 'greater', 'less', 'less_equal', 'logical_or', 'isfinite',
    'absolute', 'sum', 'add', 'multiply', 'any', 'all')}
SCOPE = ('finite named validation array operations; logical ndarray operand bytes and owned/base capacity; '
         'scalar values are not array allocations; audit snapshots, opaque Python inputs, allocator and physical RAM excluded')


def _kwargs(value):
    return {key: np.dtype(item).str if key == 'dtype' else item for key, item in value.items()}


def execute(op, args, kwargs):
    if op == 'asarray':
        return np.asarray(*args, **kwargs)
    if op == 'astype':
        return args[0].astype(**kwargs)
    return _UFUNCS[op](*args, **kwargs)


def _value(value, _seen=None, _depth=0, _budget=None):
    if _seen is None:
        _seen, _budget = set(), [4096, 1048576]
    _budget[0] -= 1
    if _budget[0] < 0 or _depth > 16:
        return dict(kind='opaque', type=type(value).__module__+'.'+type(value).__qualname__)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.nbytes > 1048576:
            return dict(kind='opaque_array', dtype=value.dtype.str, shape=list(value.shape), bytes=value.nbytes,
                        reason='object values or audit snapshot bound; no completeness claim')
        raw = value.tobytes(order='C')
        return dict(kind='array', dtype=value.dtype.str, shape=list(value.shape),
                    hex=raw.hex(), sha256=hashlib.sha256(raw).hexdigest(), bytes=value.nbytes)
    if isinstance(value, np.generic):
        if value.dtype.hasobject:
            return dict(kind='opaque', type=type(value).__module__+'.'+type(value).__qualname__)
        return dict(kind='numpy_scalar', dtype=value.dtype.str, hex=value.tobytes().hex())
    if type(value) is float:
        return dict(kind='python_scalar', type='float', value=value.hex())
    if type(value) is int and value.bit_length() > 4096:
        return dict(kind='opaque', type='builtins.int')
    if type(value) is str:
        _budget[1] -= len(value)
        if _budget[1] < 0:
            return dict(kind='opaque', type='builtins.str')
    if type(value) in (bool, int, str) or value is None:
        return dict(kind='python_scalar', type=type(value).__name__, value=value)
    if type(value) in (tuple, list):
        if id(value) in _seen or len(value) > min(4096, _budget[0]):
            return dict(kind='opaque', type=type(value).__module__+'.'+type(value).__qualname__)
        _seen.add(id(value))
        result = dict(kind='python_sequence', type=type(value).__name__,
                      values=[_value(v, _seen, _depth+1, _budget) for v in value])
        _seen.remove(id(value))
        return result
    # No repr-based identity or fictional width for opaque accepted providers.
    return dict(kind='opaque', type=type(value).__module__+'.'+type(value).__qualname__)


class _Operations:
    def __init__(self, observer=None, call=None):
        self.observer, self.record = observer, call

    def asarray(self, name, value, **kwargs):
        return self.call(name, 'asarray', value, **kwargs)

    def call(self, name, op, *args, **kwargs):
        observer = self.observer
        if observer is None:
            return execute(op, args, kwargs)
        operands = [observer.describe(v, produced=False) for v in args]
        result = execute(op, args, kwargs)
        unknown_conversion = op == 'asarray' and not isinstance(args[0], np.ndarray) and operands[0]['kind'] == 'opaque'
        if isinstance(result,np.ndarray)and self.record['site']in('gate_model_validation','receiver_scale_validation')and name in('weights_i8','scales'):
            from .gas_joined_payloads import watch_array
            watch_array(result,'validated_constructor_source','deployment',produced=not unknown_conversion)
        description = observer.describe(result, produced=not unknown_conversion)
        alias = isinstance(result, np.ndarray) and any(
            isinstance(value, np.ndarray) and np.shares_memory(result, value) for value in args)
        if op == 'asarray' and isinstance(result, np.ndarray) and not result.flags.owndata:
            alias = True
        reads = (0 if alias and op in ('asarray', 'astype') else
                 sum(value.nbytes for value in args if isinstance(value, np.ndarray)))
        writes = result.nbytes if isinstance(result, np.ndarray) and not alias and not unknown_conversion else 0
        event = dict(ordinal=len(self.record['events']), name=name, op=op, operands=operands,
                     kwargs=_kwargs(kwargs), result=description, logical_read_bytes=reads,
                     logical_write_bytes=writes, result_aliases_operand=alias)
        self.record['events'].append(event)
        observer._point += 1
        return result


class ValidationPayloadObserver:
    """A process-local observation session, inactive unless explicitly entered."""
    def __init__(self):
        from .gas_constructor_lifetimes import ConstructorLifetimes
        self.constructor_lifetimes = ConstructorLifetimes()
        self.calls, self.storage_events = [], []
        self._owners, self._live = {}, {}
        self._point = self._peak = self._owned_peak = 0
        self._token = None

    def __enter__(self):
        if _CURRENT.get() is not None or self._token is not None:
            raise RuntimeError('validation observer sessions cannot nest or reenter')
        self._token = _CURRENT.set(self)
        return self

    def __exit__(self, *error):
        _CURRENT.reset(self._token)
        self._token = None

    def _owner(self, array, produced):
        from .gas_joined_payloads import watch_array,active
        joined=active()
        watch_array(array,'validation_payload','audit_runtime',produced=produced)
        base = array
        while isinstance(base.base, np.ndarray):
            base = base.base
        key = id(base)
        previous = self._owners.get(key)
        if previous is not None and previous[0]() is base:
            return previous[1]
        token = len(self.storage_events)
        owned = produced and base is array and base.flags.owndata
        entry = dict(token=token, bytes=base.nbytes, ownership='produced' if owned else 'borrowed')
        self._live[token] = entry
        self.storage_events.append(dict(operation='observe_storage', point=self._point, **entry))
        self._peak = max(self._peak, sum(v['bytes'] for v in self._live.values()))
        self._owned_peak = max(self._owned_peak, sum(v['bytes'] for v in self._live.values() if v['ownership']=='produced'))
        def release(_):
            live = self._live.pop(token)
            if joined is not None and joined.sources is not None:joined.sources.release(dict(record='validation_storage',token=token),point=self._point)
            self.storage_events.append(dict(operation='weak_release', point=self._point, **live))
        self._owners[key] = (weakref.ref(base, release), token)
        return token

    def describe(self, value, *, produced):
        result = _value(value)
        if isinstance(value, np.ndarray):
            result['storage_token'] = self._owner(value, produced)
            from .gas_joined_payloads import active
            joined=active()
            if joined is not None:joined.bind_array_source(value,dict(record='validation_storage',token=result['storage_token']))
        return result

    def record(self):
        counts = {}
        for call in self.calls:
            counts[call['site']] = counts.get(call['site'], 0)+1
        events = [event for call in self.calls for event in call['events']]
        return deepcopy(dict(schema='autorole.gas-validation-payloads.v1', scope=SCOPE,
                    calls=self.calls, storage_events=self.storage_events, site_counts=counts,
                    logical_read_bytes=sum(e['logical_read_bytes'] for e in events),
                    logical_write_bytes=sum(e['logical_write_bytes'] for e in events),
                    peak_observed_storage_bytes=self._peak, peak_produced_storage_bytes=self._owned_peak,
                    live_storage=list(self._live.values()), complete_deployment_cost=False,
                    existing_copy_and_probability_scale_traffic_recharged=False))


@contextmanager
def validation_scope(site):
    observer = _CURRENT.get()
    if observer is None:
        yield _Operations()
        return
    call = dict(ordinal=len(observer.calls), site=site, events=[], outcome='returned', error=None)
    from .gas_joined_payloads import active
    joined=active()
    if joined is not None:joined._emit('validation_begin',site=site,ordinal=call['ordinal'])
    observer.calls.append(call)
    try:
        yield _Operations(observer, call)
    except BaseException as error:
        call['outcome'] = 'raised'
        call['error'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        if joined is not None:joined._emit('validation_end',site=site,ordinal=call['ordinal'])


__all__ = ['ValidationPayloadObserver', 'validation_scope']
