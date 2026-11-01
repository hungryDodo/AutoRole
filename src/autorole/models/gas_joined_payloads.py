"""Shared source execution clock for named logical gas payload owners.

Repeated balanced raw-row fragments are interned; original evidence is never
replaced by independent subsystem maxima. Byte/ctypes releases are production
last use, while ndarray releases use actual weak observations. Not physical RAM.
"""
from __future__ import annotations
from contextvars import ContextVar
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import weakref

import numpy as np

_ACTIVE = ContextVar('gas_joined_payload_timeline', default=None)
_COUNTED = {'deployment', 'audit_runtime', 'source_adapter', 'workspace'}
from .gas_owner_sources import source_scope, current_source


class JoinedPayloadTimeline:
    def __init__(self, *, observe_sources=False):
        if type(observe_sources) is not bool: raise ValueError('observe_sources must be boolean')
        from .gas_owner_sources import OwnerSourceWitnesses
        self.sources = OwnerSourceWitnesses(self) if observe_sources else None
        self.events=[];self.templates={};self.rows=[];self.live={};self._arrays={};self._bytes={}
        self._next=0;self._namespaces=0;self._clock=0;self._fragment=None;self._row=None
        self.peak={d:0 for d in _COUNTED};self.peak['deployment_with_workspace']=0;self.peak['all_named']=0
        self._roles={};self._named={};self._token=None;self.unresolved=[]
        self._totals={d:0 for d in _COUNTED}

    def __enter__(self):
        if _ACTIVE.get()is not None:raise RuntimeError('joined timelines cannot nest')
        self._token=_ACTIVE.set(self);return self

    def __exit__(self,*error):_ACTIVE.reset(self._token);self._token=None

    def namespace(self,kind,source_ref=None):
        value=f'{kind}:{self._namespaces}';self._namespaces+=1
        if self.sources is not None:self.sources.namespace(value,kind,current_source()if source_ref is None else source_ref)
        return value

    def _emit(self,op,**fields):
        entry=dict(op=op,**fields);self._clock+=1
        if self._fragment is not None:self._fragment.append(entry)
        else:self.events.append(entry)

    def _observe(self):
        sums=self._totals
        for domain,value in sums.items():self.peak[domain]=max(self.peak[domain],value)
        self.peak['deployment_with_workspace']=max(self.peak['deployment_with_workspace'],sums['deployment']+sums['workspace'])
        self.peak['all_named']=max(self.peak['all_named'],sum(sums.values()))

    def allocate(self,role,size,domain='deployment',*,source_ref=None):
        token=self._next;self._next+=1
        self.live[token]=dict(role=role,bytes=int(size),domain=domain)
        if domain in self._totals:self._totals[domain]+=int(size)
        self._emit('allocate',token=token,**self.live[token]);self._observe()
        if self.sources is not None:self.sources.bind(source_ref,token,view_bytes=int(size))
        return token

    def release(self,token,kind='production_last_use'):
        if token not in self.live:return
        self._emit('release',token=token,kind=kind);value=self.live.pop(token)
        if value['domain']in self._totals:self._totals[value['domain']]-=value['bytes']

    def array(self,value,role,domain='deployment',*,produced=True,adopt=None):
        base=value
        while isinstance(base.base,np.ndarray):base=base.base
        key=id(base);known=self._arrays.get(key)
        if known is not None and known[0]()is base:
            self._roles[role]=known[1];return known[1]
        token=adopt
        if token is None:token=self.allocate(role,base.nbytes,domain if produced else'external')
        self._roles[role]=token
        def released(_):self.release(token,'weak_array_release')
        self._arrays[key]=(weakref.ref(base,released),token)
        return token

    def byte_payload(self,value,role,domain='deployment'):
        known=self._bytes.get(id(value))
        if known is not None and known in self.live:self._roles[role]=known;return known
        token=self.allocate(role,len(value),domain);self._bytes[id(value)]=token;self._roles[role]=token;return token

    def buffer(self,owner,op,name,value,domain='deployment'):
        size=int(value.nbytes)if hasattr(value,'nbytes')else len(value)if isinstance(value,bytes)else int(value)
        key=(owner,name)
        before=self._clock;source_token=self._named.get(key)
        if self.sources is not None and source_token is None and op in('read','write','zero'):
            if isinstance(value,np.ndarray):
                base=value
                while isinstance(base.base,np.ndarray):base=base.base
                known=self._arrays.get(id(base))
                if known is not None and known[0]()is base:source_token=known[1]
            elif isinstance(value,bytes):source_token=self._bytes.get(id(value))
            if source_token is None and isinstance(value,(np.ndarray,bytes))and self._fragment is None:
                self.sources.missing_borrowed.append(dict(namespace=owner,field=name,bytes=size))
        if op=='allocate':
            if key in self._named:raise RuntimeError('joined named owner already allocated')
            prior=self._roles.get('constructor.model_contiguous_copy')
            if name.startswith('model_contiguous_')and self.live.get(prior,{}).get('bytes')==size:token=prior
            elif isinstance(value,np.ndarray):token=self.array(value,name,domain)
            elif isinstance(value,bytes):token=self.byte_payload(value,name,domain)
            else:token=self.allocate(name,size,domain)
            self._named[key]=token
            source_token=token
        elif op in('release','transfer'):
            token=self._named.pop(key,None)
            if token is None:raise RuntimeError('joined named release has no producer')
            if op=='transfer':self._named[('pending',owner,name)]=token;self._emit('transfer',token=token,field=name)
            elif not isinstance(value,np.ndarray):self.release(token)
        elif op not in('read','write','zero'):raise ValueError('unknown joined buffer operation')
        if self.sources is not None:self.sources.buffer(owner,op,name,size,source_token,before)

    def bind_array_source(self,value,source):
        if self.sources is None:return
        base=value
        while isinstance(base.base,np.ndarray):base=base.base
        known=self._arrays.get(id(base))
        if known is None or known[0]()is not base:raise RuntimeError('array source has no observed owner')
        self.sources.bind(source,known[1],view_bytes=value.nbytes)

    def bind_bytes_source(self,value,source):
        if self.sources is None:return
        token=self._bytes.get(id(value))
        if token is None:raise RuntimeError('packet source has no observed owner')
        self.sources.bind(source,token,view_bytes=len(value))

    def adopt_array(self,value,role,field=None):
        base=value
        while isinstance(base.base,np.ndarray):base=base.base
        existing=self._arrays.get(id(base))
        known=existing[1]if existing is not None and existing[0]()is base else None
        candidates=[(key,token)for key,token in self._named.items()if key[0]=='pending'
                    and self.live.get(token,{}).get('bytes')==value.nbytes
                    and(known is None or token==known)and(field is None or key[-1]==field)]
        token=None
        if candidates:
            key,token=candidates[-1];self._named.pop(key);self._emit('adopt',token=token,role=role)
        return self.array(value,role,adopt=token)

    def adopt_bytes(self,value,role,field):
        known=self._bytes.get(id(value))
        candidates=[(key,token)for key,token in self._named.items()if key[0]=='pending'and key[-1]==field
                    and self.live.get(token,{}).get('bytes')==len(value)and(known not in self.live or token==known)]
        if candidates:
            key,token=candidates[-1];self._named.pop(key);self._bytes[id(value)]=token;self._roles[role]=token
            self._emit('adopt',token=token,role=role);return token
        return self.byte_payload(value,role)

    def caller(self,event,**values):
        if event=='array':self.array(values['value'],values['role'])
        elif event=='packet':
            payload=values['payload'];token=self.adopt_bytes(payload,values['kind'],values['kind']+'_packet_u8')
            if values['operation']=='audit_transfer':self.release(token,'audit_transfer')
        elif event=='prediction':
            for name,array in values['fused'].items():
                if name not in('mean_logits','probabilities','probability_codes'):continue
                field={'mean_logits':'mean_f64','probabilities':'probabilities_f64','probability_codes':'codes_u8'}[name]
                token=self.adopt_array(array,'prediction.'+name,field)
                if values['operation']=='audit_transfer':self.release(token,'audit_transfer')

    def runtime(self,components,tick=None):
        # Slots alias actual producer identities. Missing identity remains an
        # explicit gap; a slot declaration is never a second allocation.
        candidates={'current_q_row':['actor_row'], 'receiver_prediction':['prediction.mean_logits','prediction.probabilities','prediction.probability_codes'],
                    'retained_score_packets':['score'], 'pending_feedback_payload':['feedback']}
        for name,size in components.items():
            if not size:continue
            roles=candidates[name];known=sum(self.live.get(self._roles.get(role),{}).get('bytes',0)for role in roles)
            if known!=size:
                gap=f'runtime alias {name}: expected{size} observed{known}'
                if gap not in self.unresolved:self.unresolved.append(gap)
        self._emit('runtime',components=dict(components),tick=tick)

    def boundary(self,event):
        kind=event['boundary']
        if kind=='row_begin':
            if self._fragment is not None:raise RuntimeError('row fragment already open')
            self._row=dict(second=event['second'],sample=event['sample'],before=dict(self.live),first=self._next)
            self._fragment=[]
            self._row['source_token']=self.byte_payload(event['row_bytes'],'source_row','source_adapter')
        elif kind=='row_end':
            self.release(self._row['source_token'],'source_production_last_use')
            if self.live!=self._row['before']:raise RuntimeError('raw row retained a cross-fragment payload')
            first=self._row['first'];baseline={token:f'b{at}'for at,token in enumerate(self._row['before'])}
            def normalize(entry):
                result=dict(entry)
                if 'token'in result:result['token']=baseline.get(result['token'],f'r{result["token"]-first}')
                return result
            template=dict(before={baseline[t]:v for t,v in self._row['before'].items()},events=[normalize(e)for e in self._fragment])
            payload=json.dumps(template,sort_keys=True,separators=(',',':')).encode();digest=hashlib.sha256(payload).hexdigest()
            self.templates.setdefault(digest,template)
            if self.rows and self.rows[-1]['template']==digest and self.rows[-1]['second']==event['second']:
                self.rows[-1]['count']+=1
            else:self.rows.append(dict(second=event['second'],first_sample=event['sample'],count=1,template=digest))
            self._fragment=None;self._row=None
            self._emit('balanced_rows',template=digest,second=event['second'],sample=event['sample'])
        elif kind in('frontend_feature','actor_row'):
            self.array(event['array'],kind)
            self.bind_array_source(event['array'],dict(record=kind,**{k:v for k,v in event.items()if k in('second','tick','node')}))
        else:self._emit('boundary',name=kind,**{k:v for k,v in event.items()if k in('second','tick','node')})

    def record(self):
        if self._fragment is not None:raise RuntimeError('joined row fragment unfinished')
        return deepcopy(dict(schema='autorole.gas-joined-payload-timeline.v1',events=self.events,row_templates=self.templates,row_runs=self.rows,
                             peak=self.peak,live=[dict(token=t,**v)for t,v in self.live.items()if v['domain']!='external'],
                             unresolved=self.unresolved,clock_steps=self._clock,complete_deployment_cost=False,
                             unadopted_transfers=[dict(owner=str(k),token=t)for k,t in self._named.items()if k[0]=='pending'and t in self.live],
                             scope='actual named logical owners and ndarray weak releases; byte/ctypes production transfers are not physical frees; audit snapshots and VM excluded'))


def active():return _ACTIVE.get()
def namespace(kind,source_ref=None):
    observer=active();return observer.namespace(kind,source_ref)if observer is not None else None
def watch_array(value,role,domain='deployment',*,produced=True):
    observer=active()
    if observer is not None:observer.array(value,role,domain,produced=produced)
    return value
def buffer(owner,op,name,value,domain='deployment'):
    observer=active()
    if observer is not None:observer.buffer(owner,op,name,value,domain)

def source_buffer_weak_release(owner,field,size):
    observer=active()
    if observer is not None and observer.sources is not None:
        token=observer._named.get((owner,field))
        observer.sources.buffer(owner,'release',field,int(size),token,observer._clock)
