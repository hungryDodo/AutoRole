"""Metadata-only source witnesses for the joined named-owner timeline.

Raw row fragments are checked by their separate external-byte lifetime recipe.
No witness retains an array, packet, address or source-row body.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import json

_SOURCE = ContextVar('gas_joined_owner_source', default=None)


@contextmanager
def source_scope(record, **key):
    token = _SOURCE.set(dict(record=record, **key))
    try: yield
    finally: _SOURCE.reset(token)


def current_source(): return deepcopy(_SOURCE.get())


class OwnerSourceWitnesses:
    def __init__(self, timeline):
        self.timeline = timeline
        self.namespaces, self.events, self.bindings, self.releases = [], [], [], []
        self.missing_borrowed=[]
        self._namespace = {}; self._by_source = {}

    def namespace(self, identity, kind, source):
        entry = dict(identity=identity, kind=kind, source=deepcopy(source))
        self._namespace[identity] = entry; self.namespaces.append(entry)

    def buffer(self, namespace, operation, field, size, token, before):
        if self.timeline._fragment is not None: return
        self.events.append(dict(namespace=namespace, operation=operation, field=field, bytes=size,
                                token=token, clock_before=before, clock_after=self.timeline._clock))

    def bind(self, source, token, *, view_bytes=None):
        if self.timeline._fragment is not None: return
        if source is None: return
        key = json.dumps(source, sort_keys=True, separators=(',', ':'))
        previous = self._by_source.get(key)
        if previous is not None:
            if previous != token: raise RuntimeError('source identity maps to different owners')
            return
        self._by_source[key] = token
        self.bindings.append(dict(source=deepcopy(source), token=token, view_bytes=view_bytes,
                                  clock=self.timeline._clock))

    def release(self, source, **metadata):
        if self.timeline._fragment is not None: return
        key = json.dumps(source, sort_keys=True, separators=(',', ':'))
        if key not in self._by_source: raise RuntimeError('source release lacks owner binding')
        self.releases.append(dict(source=deepcopy(source), token=self._by_source[key],
                                  clock=self.timeline._clock, metadata=metadata))

    def record(self, timeline_record):
        raw = json.dumps(timeline_record, sort_keys=True, separators=(',', ':')).encode()
        return deepcopy(dict(schema='autorole.gas-owner-source-witnesses.v2',
            timeline_sha256=hashlib.sha256(raw).hexdigest(), namespaces=self.namespaces,
            buffer_events=self.events, bindings=self.bindings, source_releases=self.releases,missing_borrowed=self.missing_borrowed,
            complete_owner_coverage=False, scope='metadata-only source-to-owner bindings; external source inventory and lifetime validation required'))
