"""Weak last-use witnesses for two already charged constructor array sites."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import weakref

import numpy as np


class ConstructorLifetimes:
    def __init__(self):
        self.bindings, self.events, self.live = [], [], {}
        self._references = []

    def observe(self, site, field, array, source):
        from .gas_joined_payloads import watch_array
        watch_array(array,'constructor.'+site,'deployment',produced=source is None or array is not source)
        copied = source is None or array is not source
        raw = array.tobytes()
        token = len(self.bindings)
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:joined.bind_array_source(array,dict(record='constructor',token=token))
        entry = dict(token=token, site=site, field=field, bytes=array.nbytes, dtype=array.dtype.str,
                     shape=list(array.shape), sha256=hashlib.sha256(raw).hexdigest(), hex=raw.hex(),
                     aliases_source=not copied, added_traffic_bytes=0)
        self.bindings.append(entry)
        if copied:
            self.live[token] = array.nbytes
            self.events.append(dict(operation='observe', token=token, bytes=array.nbytes))
            def release(_):
                size = self.live.pop(token)
                if joined is not None and joined.sources is not None:joined.sources.release(dict(record='constructor',token=token))
                self.events.append(dict(operation='weak_release', token=token, bytes=size))
            self._references.append(weakref.ref(array, release))

    def record(self):
        return deepcopy(dict(schema='autorole.gas-constructor-array-lifetimes.v1', bindings=self.bindings,
                             events=self.events, live_produced_arrays=dict(self.live),
                             added_traffic_bytes=0, complete_deployment_cost=False,
                             scope='initial belief-code producer and model contiguous-copy ndarray last use only; existing traffic retained once; no audit snapshot or physical RAM closure'))


def observe_constructor_array(site, field, array, *, source=None):
    from .gas_validation_payloads import _CURRENT
    observer = _CURRENT.get()
    if observer is not None:
        observer.constructor_lifetimes.observe(site, field, array, source)
    return array


def validate_constructor_lifetimes(record, *, expected_bindings):
    """Check independently supplied ordered source/value identities and releases."""
    required={'schema','bindings','events','live_produced_arrays','added_traffic_bytes','complete_deployment_cost','scope'}
    if (type(record)is not dict or set(record)!=required
            or record['schema']!='autorole.gas-constructor-array-lifetimes.v1'
            or record['complete_deployment_cost']is not False or type(record['added_traffic_bytes'])is not int
            or record['added_traffic_bytes']!=0 or type(record['bindings'])is not list
            or len(record['bindings'])!=len(expected_bindings)):
        raise ValueError('constructor lifetime schema/count differs')
    expected=[];live={};at=0;seen=set()
    for index,(observed,binding)in enumerate(zip(record['bindings'],expected_bindings)):
        site,field,value,aliases=binding
        array=np.asarray(value);raw=array.tobytes()
        row=dict(token=index,site=site,field=field,bytes=array.nbytes,dtype=array.dtype.str,shape=list(array.shape),
                 sha256=hashlib.sha256(raw).hexdigest(),hex=raw.hex(),aliases_source=aliases,added_traffic_bytes=0)
        if not _same(observed,row):raise ValueError('constructor source/value binding differs')
        expected.append(row)
    for event in record['events']:
        if type(event)is not dict or set(event)!={'operation','token','bytes'}or type(event['token'])is not int or type(event['bytes'])is not int:
            raise ValueError('constructor lifetime event differs')
        token=event['token']
        if not 0<=token<len(expected)or expected[token]['aliases_source']or event['bytes']!=expected[token]['bytes']:
            raise ValueError('constructor lifetime payload differs')
        if event['operation']=='observe':
            if token in seen:raise ValueError('constructor allocation duplicated')
            seen.add(token);live[token]=event['bytes']
        elif event['operation']=='weak_release':
            if token not in live:raise ValueError('constructor release without owner')
            live.pop(token)
        else:raise ValueError('constructor operation differs')
    if seen!={i for i,v in enumerate(expected)if not v['aliases_source']}or not _same(record['live_produced_arrays'],live):
        raise ValueError('constructor lifetime omission or live total differs')
    return dict(bindings=len(expected),copied_or_produced_arrays=len(seen),unreleased_produced_arrays=len(live),
                added_traffic_bytes=0,complete_deployment_cost=False)


def _same(left,right):
    if type(left)is not type(right):return False
    if isinstance(right,dict):return set(left)==set(right)and all(_same(left[k],right[k])for k in right)
    if isinstance(right,list):return len(left)==len(right)and all(_same(a,b)for a,b in zip(left,right))
    return left==right
