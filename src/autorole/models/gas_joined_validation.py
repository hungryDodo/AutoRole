"""Independent replay of shared owner events and balanced row templates."""
from __future__ import annotations
from collections import Counter
import hashlib
import json

_DOMAINS={'deployment','audit_runtime','source_adapter','workspace'}


def _fail(message):raise ValueError('joined timeline: '+message)


def _number(value):
    if type(value)is not int or value<0:_fail('nonnegative integer differs')
    return value


def validate_joined_timeline(record, *, expected_rows_per_bin, byte_frontend=None):
    required={'schema','events','row_templates','row_runs','peak','live','unresolved','clock_steps','complete_deployment_cost','unadopted_transfers','scope'}
    if type(record)is not dict or set(record)!=required or record['schema']!='autorole.gas-joined-payload-timeline.v1' or record['complete_deployment_cost']is not False:
        _fail('schema differs')
    if record['unresolved']or record['unadopted_transfers']:_fail('unresolved alias or transfer')
    live={};roles={};pending={};seen=set();peak={d:0 for d in _DOMAINS};peak.update(deployment_with_workspace=0,all_named=0)
    rows=Counter();observed_runs=[];clock=0;token_lengths={};local_seen=set();replayed_templates=set()

    def observe(state):
        sums={d:sum(v['bytes']for v in state.values()if v['domain']==d)for d in _DOMAINS}
        for d,v in sums.items():peak[d]=max(peak[d],v)
        peak['deployment_with_workspace']=max(peak['deployment_with_workspace'],sums['deployment']+sums['workspace'])
        peak['all_named']=max(peak['all_named'],sum(sums.values()))

    def apply(event,state,*,local=False):
        nonlocal clock
        if type(event)is not dict or type(event.get('op'))is not str:_fail('event schema differs')
        op=event['op'];clock+=1
        if op=='allocate':
            if set(event)!={'op','token','role','bytes','domain'}:_fail('allocation schema')
            token=event['token'];_number(event['bytes'])
            if token in state or type(event['role'])is not str or event['domain']not in _DOMAINS|{'model','persistent','external'}:_fail('allocation identity')
            if not local:
                _number(token)
                if token in seen:_fail('reused global owner')
                seen.add(token);roles[event['role']]=token
            else:
                if type(token)is not str or not token.startswith('r')or not token[1:].isdigit()or token in local_seen:_fail('local owner reused')
                local_seen.add(token)
            state[token]={k:event[k]for k in('role','bytes','domain')};observe(state)
        elif op=='release':
            if set(event)!={'op','token','kind'}or event['token']not in state:_fail('release without live owner')
            state.pop(event['token']);pending.pop(event['token'],None)
        elif op=='transfer':
            if event['token']not in state or event['token']in pending:_fail('transfer identity')
            pending[event['token']]=event['field']
        elif op=='adopt':
            expected={'model_output':'returned_output_i32','prediction.mean_logits':'mean_f64','prediction.probabilities':'probabilities_f64','prediction.probability_codes':'codes_u8','score':'score_packet_u8','feedback':'feedback_packet_u8'}
            token=event['token'];role=event['role']
            if token not in state or role not in expected or pending.get(token)!=expected[role]:_fail('adoption source differs')
            pending.pop(token);roles[role]=token
        elif op=='runtime':
            wanted={'current_q_row':['actor_row'],'receiver_prediction':['prediction.mean_logits','prediction.probabilities','prediction.probability_codes'],'retained_score_packets':['score'],'pending_feedback_payload':['feedback']}
            if set(event['components'])!=set(wanted):_fail('runtime component set')
            for key,size in event['components'].items():
                _number(size)
                if size and sum(state.get(roles.get(role),{}).get('bytes',0)for role in wanted[key])!=size:_fail('runtime alias differs')
        elif op in('checkpoint','validation_begin','validation_end','boundary'):pass
        else:_fail('unknown event')

    templates=record['row_templates']
    if type(templates)is not dict:_fail('row template map')
    for digest,template in templates.items():
        encoded=json.dumps(template,sort_keys=True,separators=(',',':')).encode()
        if hashlib.sha256(encoded).hexdigest()!=digest:_fail('row template hash')
        if set(template)!={'before','events'}:_fail('row template schema')

    for event in record['events']:
        if event.get('op')!='balanced_rows':apply(event,live);continue
        clock+=1
        if set(event)!={'op','template','second','sample'}or event['template']not in templates:_fail('row reference')
        second,sample=event['second'],event['sample'];_number(second);_number(sample)
        if sample!=rows[second]:_fail('row sample order')
        template=templates[event['template']]
        before=template['before'];keys=sorted(before,key=lambda k:int(k[1:]))
        if any(key!=f'b{i}'for i,key in enumerate(keys))or list(live.values())!=[before[k]for k in keys]:_fail('row coexisting baseline differs')
        state={k:dict(before[k])for k in keys}
        local_seen.clear()
        allocations=Counter((e['role'],e['bytes'])for e in template['events']if e.get('op')=='allocate')
        if byte_frontend is not None:
            channels=8*len(byte_frontend['selected_nodes'])
            for role,size,count in[('parser_digits',1024,channels),('parser_result',8,channels),('adapter_output',8*channels,1),('field_spans',368,1)]:
                if sum(n for(r,_),n in allocations.items()if r==role)!=count or allocations[role,size]!=count:_fail('raw owner multiplicity/capacity')
            token_allocations=Counter({size:n for(role,size),n in allocations.items()if role=='selected_token'})
            if sum(token_allocations.values())!=channels:_fail('selected token multiplicity')
            token_lengths.setdefault(second,Counter()).update(token_allocations)
        if event['template']not in replayed_templates:
            for item in template['events']:apply(item,state,local=True)
            if state!=before:_fail('row fragment is not balanced')
            replayed_templates.add(event['template'])
        else:clock+=len(template['events'])
        rows[second]+=1
        if observed_runs and observed_runs[-1]['second']==second and observed_runs[-1]['template']==event['template']:observed_runs[-1]['count']+=1
        else:observed_runs.append(dict(second=second,first_sample=sample,count=1,template=event['template']))
    expected_counts={i:count for i,count in enumerate(expected_rows_per_bin)}
    if dict(rows)!=expected_counts or observed_runs!=record['row_runs']:_fail('row multiplicities differ')
    if byte_frontend is not None:
        for item in byte_frontend['per_bin_parser_histograms']:
            expected=Counter()
            for entry in item['histogram']:expected[len(bytes.fromhex(entry['token_hex']))]+=entry['count']
            if token_lengths[item['second_index']]!=expected:_fail('selected-token byte identity distribution')
    if record['peak']!=peak or any(type(value)is not int for value in record['peak'].values()):_fail('peak replay differs')
    expected_live=[dict(token=t,**v)for t,v in live.items()if v['domain']!='external']
    if record['live']!=expected_live or _number(record['clock_steps'])!=clock:_fail('end ownership or clock differs')
    dangling=[t for t in pending if t in live]
    if dangling:_fail('unadopted live transfers')
    if any(v['domain']in('deployment','audit_runtime','source_adapter')for v in live.values()):_fail('transient owner retained at trial end')
    return dict(peak=peak,rows=sum(rows.values()),row_templates=len(templates),clock_steps=clock,
                reservations={domain:sum(v['bytes']for v in live.values()if v['domain']==domain)for domain in('workspace','model','persistent')},
                unique_global_owners=len(seen),shared_owner_replay_complete=True,complete_deployment_cost=False)


__all__=['validate_joined_timeline']
