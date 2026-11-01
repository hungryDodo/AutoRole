"""Independent source-ID and ordered buffer-event join for owner witnesses."""
import json


def _fail(message): raise ValueError('owner buffer sources: ' + message)
def marker(source): return json.dumps(source,sort_keys=True,separators=(',',':'))


def _expected(legacy):
    execution=legacy['execution_buffers'];rows={}
    def add(source,kind,events):
        key=marker(source)
        if key in rows:_fail('duplicate expected source')
        rows[key]=(kind,events)
    for item in execution['kernel_setup']['per_instance']:
        add(dict(record='kernel_setup',kind=item['kind'],node=item['node']),'setup',item['setup']['bridge_buffers']['events'])
    for call in execution['kernel']['calls']:
        add(dict(record='kernel_call',ordinal=call['ordinal'],kind=call['kind'],node=call['node']),'bridge',call['bridge_buffers']['events'])
    for call in execution.get('gate',{}).get('calls',[]):
        add(dict(record='gate_call',ordinal=call['ordinal'],tick=call['tick'],node=call['node']),'bridge',call['bridge_buffers']['events'])
    for call in execution['wire']['calls']:
        add(dict(record='wire_call',ordinal=call['call_ordinal']),'wire',call['events'])
    for fusion in execution['receiver']['fusions']:
        add(dict(record='receiver_fusion',decision_tick=fusion['decision_tick']),'receiver',fusion['events'])
    for ordinal,call in enumerate(legacy['finite_payload_execution']['cache_l1_calls']):
        add(dict(record='cache_l1',ordinal=ordinal,tick=call['tick'],node=call['node']),'cache_l1',call['record']['events'])
    return rows


def validate_buffer_sources(sidecar,legacy,*,clock_events):
    """Legacy is already validated; rows are checked separately against bytes."""
    expected=_expected(legacy);groups={};source_to_namespace={};adapter_namespaces=0;source_order={}
    for item in sidecar['namespaces']:
        if type(item)is not dict or set(item)!={'identity','kind','source'} or type(item['identity'])is not str or item['identity']in groups:_fail('namespace schema/identity')
        identity=item['identity'];groups[identity]=[]
        if item['source']is None:
            if item['kind']!='adapter':_fail('unbound non-row namespace')
            adapter_namespaces+=1;continue
        key=marker(item['source'])
        if key not in expected or key in source_to_namespace or item['kind']!=expected[key][0]:_fail('namespace source bijection')
        source_to_namespace[key]=identity
        source_order.setdefault(item['source']['record'],[]).append(key)
    if set(source_to_namespace)!=set(expected):_fail('missing source namespace')
    for record,keys in source_order.items():
        if keys!=[key for key in expected if json.loads(key)['record']==record]:_fail('source namespace call order differs')
    for item in sidecar['buffer_events']:
        if type(item)is not dict or set(item)!={'namespace','operation','field','bytes','token','clock_before','clock_after'} or item['namespace']not in groups:_fail('buffer schema')
        if any(type(item[k])is not int or item[k]<0 for k in('bytes','clock_before','clock_after')) or item['clock_before']>item['clock_after']:_fail('buffer type/clock')
        if item['token']is not None and(type(item['token'])is not int or item['token']<0):_fail('buffer token type')
        groups[item['namespace']].append(item)
    bound_namespaces=set(source_to_namespace.values())
    if any(events for name,events in groups.items()if name not in bound_namespaces):_fail('row namespace leaked global events')
    allocations={e['token']:(clock,e)for clock,e in clock_events.items()if e['op']=='allocate'}
    releases={e['token']:clock for clock,e in clock_events.items()if e['op']=='release'}
    requirements=[];field_tokens={};last_use={}
    checkpoints={e['call_ordinal']:(clock,e)for clock,e in clock_events.items()if e['op']=='checkpoint'and e.get('site')=='before_kernel'}
    for record,keys in source_order.items():
        previous=-1
        for key in keys:
            stream=groups[source_to_namespace[key]]
            if not stream:continue
            lo,hi=stream[0]['clock_before'],stream[-1]['clock_after']
            if lo<previous:_fail('source namespace execution position differs')
            previous=hi
            ref=json.loads(key)
            if record=='kernel_call':
                ordinal=ref['ordinal'];clock,event=checkpoints[ordinal]
                if event['kind']!=ref['kind']or event['node']!=ref['node']or lo<=clock or ordinal+1 in checkpoints and hi>=checkpoints[ordinal+1][0]:_fail('kernel source/checkpoint interval differs')
            elif record=='gate_call':
                before=[c for c,e in clock_events.items()if e['op']=='checkpoint'and e.get('site')=='gate_input'and e.get('tick')==ref['tick']and e.get('node')==ref['node']]
                after=[c for c,e in clock_events.items()if e['op']=='checkpoint'and e.get('site')=='score_encode'and e.get('tick')==ref['tick']and e.get('node')==ref['node']]
                if len(before)!=1 or len(after)!=1 or not before[0]<=lo<=hi<after[0]:_fail('gate source/checkpoint interval differs')
            elif record=='receiver_fusion':
                before=[c for c,e in clock_events.items()if e['op']=='checkpoint'and e.get('site')=='receiver_fuse'and e.get('tick')==ref['decision_tick']]
                if len(before)!=1 or lo<before[0]:_fail('fusion source/checkpoint interval differs')
    for source,identity in source_to_namespace.items():
        kind,expected_events=expected[source];events=groups[identity];live={};fields={};last_clock=0
        if len(events)!=len(expected_events):_fail('source event multiplicity')
        for item,event in zip(events,expected_events):
            op=event.get('op',event.get('operation'));field=event.get('component',event.get('field'));size=event['bytes']
            if(item['operation'],item['field'],item['bytes'])!=(op,field,size):_fail('source event order/value')
            before,after,token=item['clock_before'],item['clock_after'],item['token']
            if before<last_clock:_fail('source clock rewinds')
            last_clock=after
            if op=='allocate':
                if field in live or token not in allocations:_fail('allocation source identity')
                clock,allocation=allocations[token]
                domain={'ctypes_model':'model','ctypes_state':'persistent','ctypes_workspace':'workspace'}.get(field,'deployment')if kind=='setup'else'deployment'
                if allocation['bytes']!=size or allocation['domain']!=domain:_fail('source owner capacity/domain')
                allowed={field,'constructor.model_contiguous_copy'}if field.startswith('model_contiguous_')else{field}
                if allocation['role']not in allowed:_fail('source owner role')
                if after==before+1:
                    if clock!=after or clock_events[after]!=allocation:_fail('allocation source clock')
                elif after==before:
                    if clock>before or not field.startswith('model_contiguous_'):_fail('undeclared allocation alias')
                else:_fail('allocation emitted unexpected events')
                live[field]=token;fields[field]=token
                requirements.append(dict(token=token,bytes=size,domain=domain,role=allocation['role'],source=json.loads(source),field=field))
            elif op in('release','transfer'):
                if live.pop(field,None)!=token:_fail('release/transfer source identity')
                if op=='transfer':
                    observed=clock_events.get(after)
                    if after!=before+1 or observed!={'op':'transfer','token':token,'field':field}:_fail('transfer clock/producer')
                elif token in releases and releases[token]<before:_fail('source released before declared last use')
            elif op in('read','write','zero'):
                if after!=before:_fail('read/write invented owner event')
                if field in live and token!=live[field]:_fail('read/write source owner swap')
                if token is not None:
                    if token not in allocations or allocations[token][0]>before or releases.get(token,10**30)<=before:_fail('read/write outside lifetime')
                    if allocations[token][1]['bytes']<size:_fail('read/write exceeds concrete owner capacity')
                    last_use[str(token)]=max(last_use.get(str(token),0),before)
            else:_fail('unknown source operation')
        if kind=='setup':
            if set(live)!={'ctypes_model','ctypes_state','ctypes_workspace'}:_fail('setup retained source inventory')
        elif live:_fail('source namespace retains unexpected payload')
        field_tokens[source]=fields
    return dict(requirements=requirements,source_field_tokens=field_tokens,last_use_clock_by_token=last_use,
                namespace_count=len(expected),source_event_count=len(sidecar['buffer_events']),row_adapter_namespaces=adapter_namespaces,
                complete_deployment_cost=False)
