"""Source-site caller arrays and production transfers, separate from audit retention.

Weak releases concern the named NumPy copies only. Immutable packets and
receiver predictions are transferred to retained audit records, not destroyed.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import weakref

import numpy as np

from .gas_initialization import typed_event


def validate_ownership_backend(library, mode):
    """Reject unsupported observation before any source iterator is advanced."""
    if (library is None or not getattr(library, 'supports_payload_traffic', False)
            or not getattr(library, 'supports_setup_traffic', False)):
        raise ValueError('ownership observation requires payload and setup capabilities')
    if mode in {'LOCAL_EXIT', 'DIRECT_CONTEXT_H1', 'HELD_CONTEXT_H8'}:
        from .gas_gate_execution import _library_ok
        if not _library_ok(library):
            raise ValueError('ownership observation requires the concrete gate ABI')


def local_initialization_record(mode, cache_input, cache_output, cache_valid, local_exit_tick):
    """Called immediately after the actual mode-specific zeroing sites."""
    events = []
    for name, value in [('cache_input', cache_input), ('cache_output', cache_output),
                        ('cache_valid', cache_valid), ('local_exit_tick', local_exit_tick)]:
        if value is not None:
            events.append(typed_event('src/autorole/models/gas_policy.py',
                                      '_rollout_policy_rows.'+name+'=np.zeros', name, 'write', value))
    return dict(schema='autorole.gas_initialization_record.v1', owner='LocalPolicyArrays',
                resets=[dict(origin='constructor', reset_index=0, events=events)])


def array_identity(value):
    array = np.asarray(value)
    if array.dtype not in (np.dtype('uint8'), np.dtype('int32'), np.dtype('float64')):
        raise ValueError('caller payload dtype is unsupported')
    body = array.astype(array.dtype.newbyteorder('<'), copy=False).tobytes()
    return dict(dtype=array.dtype.name, shape=list(array.shape), bytes=array.nbytes,
                sha256=hashlib.sha256(body).hexdigest())


class CallerOwnership:
    def __init__(self):
        self.events = []
        self._arrays = {}
        self._packet = None
        self._prediction = None

    def _event(self, event_name, **fields):
        self.events.append(dict(ordinal=len(self.events), event=event_name, **fields))

    def array(self, value, component, *, tick, node):
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:
            joined.caller('array',value=value,role=component)
            joined.bind_array_source(value,dict(record='caller',ordinal=len(self.events),field=component))
        token = f'{component}:{tick}:{node}'
        if token in self._arrays:
            raise RuntimeError('duplicate caller copy')
        identity = dict(token=token, component=component, tick=tick, node=node,
                        **array_identity(value))
        source_ref=dict(record='caller',ordinal=len(self.events),field=component)
        def released(_):
            self._arrays.pop(token)
            if joined is not None and joined.sources is not None:joined.sources.release(source_ref,caller_release_ordinal=len(self.events))
            self._event('weak_release', **identity)
        self._arrays[token] = (weakref.ref(value, released), identity)
        self._event('array', **identity)

    def phase(self, kind, *, tick, node=None, transient_bytes=0, runtime):
        live = [entry[1] for entry in self._arrays.values()]
        if any(entry[0]() is None for entry in self._arrays.values()):
            raise RuntimeError('caller weak release callback was not observed')
        base = runtime.live_payloads()
        # Receiver named phases include their transferred outputs; the caller
        # registers that shared identity only after the producer returns.
        self._event('phase', phase=kind, tick=tick, node=node,
                    live_tokens=[entry['token'] for entry in live],
                    caller_array_bytes=sum(entry['bytes'] for entry in live),
                    runtime_components=base, transient_bytes=int(transient_bytes),
                    known_coexisting_bytes=sum(base.values())+sum(entry['bytes'] for entry in live)+int(transient_bytes))

    def packet(self, operation, payload, *, kind, tick, node=None):
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:
            joined.caller('packet',operation=operation,payload=payload,kind=kind)
            joined.bind_bytes_source(payload,dict(record='caller',ordinal=len(self.events),field=kind))
        identity = dict(kind=kind, tick=tick, node=node, bytes=len(payload),
                        sha256=hashlib.sha256(payload).hexdigest())
        if operation == 'acquire':
            if self._packet is not None:
                raise RuntimeError('production packet remains live at next encode')
            self._packet = identity
        elif operation == 'audit_transfer':
            if self._packet != identity:
                raise RuntimeError('production packet transfer differs')
            self._packet = None
        else:
            raise ValueError('unknown packet ownership operation')
        self._event('packet', operation=operation, **identity)

    def prediction(self, operation, fused, *, tick):
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:
            joined.caller('prediction',operation=operation,fused=fused)
            for field in('mean_logits','probabilities','probability_codes'):
                joined.bind_array_source(fused[field],dict(record='caller',ordinal=len(self.events),field=field))
        identity = {name: array_identity(fused[name]) for name in
                    ('mean_logits', 'probabilities', 'probability_codes')}
        if operation == 'acquire':
            if self._prediction is not None:
                raise RuntimeError('production prediction remains live at next fusion')
            self._prediction = identity
        elif operation == 'audit_transfer':
            if self._prediction != identity:
                raise RuntimeError('prediction ownership transfer differs')
            self._prediction = None
        else:
            raise ValueError('unknown prediction ownership operation')
        self._event('prediction', operation=operation, tick=tick, payloads=identity)

    def record(self, *, mode, digest):
        if self._arrays or self._packet is not None or self._prediction is not None:
            raise RuntimeError('caller production payloads remain live at record boundary')
        phases = [event for event in self.events if event['event'] == 'phase']
        return dict(schema='autorole.gas-caller-ownership.v1', mode=mode,
                    input_feature_sha256=digest, events=deepcopy(self.events),
                    known_coexisting_payload_peak_bytes=max((p['known_coexisting_bytes'] for p in phases), default=0),
                    end_live_arrays=0, end_production_packets=0, end_production_predictions=0,
                    scope='weak releases of named caller NumPy copies; explicit packet/prediction production-to-audit transfers; phase-local coexisting known payloads',
                    excludes='audit retention, caller L1 scratch, validation, parser, unobserved temporaries, allocator and physical RAM')


__all__ = ['CallerOwnership', 'array_identity']
