"""Bidirectional named-owner/source coverage anchored to prior actual execution.

The caller must authenticate reference_core against the frozen evidence index.
Its raw timeline anchors executed phase order; source coverage is checked here
against distinct validated subsystem records, never an old completeness flag.
"""
import hashlib
import json
from .gas_caller_validation import _same
from .gas_owner_buffer_sources import marker,validate_buffer_sources
from .gas_joined_validation import validate_joined_timeline
from .gas_joined_row_owners import validate_joined_row_owners


def _fail(message):raise ValueError('owner source coverage: '+message)


def _borrowed_reads(sidecar,legacy,buffers,bindings):
    namespaces={n['identity']:n['source']for n in sidecar['namespaces']};execution=legacy['execution_buffers'];wires=execution['wire']['calls']
    kernel={(s['tick'],s['node'],s['kind']):c for s,c in zip(execution['kernel_action_schedule'],execution['kernel']['calls'])}
    caller=legacy['ownership_execution']['caller']['events'];count=0;persistent=0
    def field(source,name):return buffers['source_field_tokens'][marker(source)][name]
    def returned(call):return bindings[marker(dict(record='kernel_return',ordinal=call['ordinal']))]['token']
    def copied(tick,node,component):
        events=[e for e in caller if e['event']=='array'and e['tick']==tick and e['node']==node and e['component']==component]
        if len(events)!=1:_fail('borrowed caller-copy source is not unique')
        return bindings[marker(dict(record='caller',ordinal=events[0]['ordinal'],field=component))]['token']
    for event in sidecar['buffer_events']:
        if event['operation']!='read':continue
        source=namespaces[event['namespace']];name=event['field'];wanted=None;required=False
        if source['record']=='wire_call':
            call=wires[source['ordinal']];op=call['op']
            if name in{'score_packet_u8_borrowed','feedback_packet_u8_borrowed'}:
                kind='score'if op=='decode_score'else'feedback'
                candidates=[c for c in wires[:source['ordinal']]if c['op']=='encode_'+kind and c['packet_hex']==call['packet_hex']]
                if len(candidates)!=1:_fail('borrowed packet producer is not unique')
                wanted=field(dict(record='wire_call',ordinal=candidates[0]['call_ordinal']),kind+'_packet_u8');required=True
            elif name in{'decoded_score_acc_i32','decoded_feedback_codes_u8'}:
                kind='score'if name=='decoded_score_acc_i32'else'feedback'
                candidates=[c for c in wires[:source['ordinal']]if c['op']=='decode_'+kind and c['packet_hex']==call['packet_hex']]
                if not candidates:_fail('borrowed decoded producer omitted')
                wanted=field(dict(record='wire_call',ordinal=candidates[-1]['call_ordinal']),'score_acc_i32'if kind=='score'else'feedback_codes_u8');required=True
            elif name=='feedback_codes_u8_borrowed':
                wanted=field(dict(record='receiver_fusion',decision_tick=call['tick']),'codes_u8');required=True
            elif name=='score_acc_i32_borrowed':
                kind='affine'if call['branch']==0 else'mlp';k=kernel.get((call['tick'],call['node_id'],kind))
                wanted=returned(k)if k is not None else copied(call['tick'],call['node_id'],'cache_output_copy');required=True
        elif source['record']=='gate_call':
            if name=='caller_cheap_accumulators_i32':wanted=returned(kernel[(source['tick'],source['node'],'affine')]);required=True
            elif name=='caller_probability_codes_u8':
                component='local_exit_context'if legacy['raw_rollout_counters']['mode']=='LOCAL_EXIT'else'belief_context'
                wanted=copied(source['tick'],source['node'],component);required=True
        elif source['record']=='cache_l1':
            if name=='current_i8_borrowed':wanted=bindings[marker(dict(record='actor_row',tick=source['tick']))]['token'];required=True
            elif name=='previous_i8_borrowed':
                if event['token']is not None:_fail('persistent cache read aliases transient owner')
                persistent+=1
        elif source['record']=='receiver_fusion'and name in{'cache_acc_i32','cache_branch_u8','branch_scales_f64'}:
            if event['token']is not None:_fail('persistent receiver/model read aliases transient owner')
        if required:
            if event['token']!=wanted:_fail('borrowed read exact producer differs')
            count+=1
    return count,persistent


def _clocks(timeline):
    clock=0;events={}
    for event in timeline['events']:
        if event['op']=='balanced_rows':clock+=len(timeline['row_templates'][event['template']]['events'])
        clock+=1;events[clock]=event
    if clock!=timeline['clock_steps']:_fail('expanded execution clock differs')
    return events


def _expectations(core,legacy):
    expected={};weak={};v=core['validation'];ctor=core['constructors'];caller=legacy['ownership_execution']['caller']['events']
    def add(source,size,domain,role=None,producer=None):
        key=marker(source)
        if key in expected:_fail('duplicate expected binding')
        expected[key]=dict(size=size,domain=domain,role=role,producer=producer)
    transferred={event['result']['storage_token']for call in v['calls']for event in call['events']
                 if(call['site']=='gate_model_validation'and event['name']=='weights_i8')or(call['site']=='receiver_scale_validation'and event['name']=='scales')}
    for event in v['storage_events']:
        source=dict(record='validation_storage',token=event['token']);key=marker(source)
        if event['operation']=='observe_storage':
            domain='deployment'if event['token']in transferred else'audit_runtime'if event['ownership']=='produced'else None
            add(source,event['bytes'],domain,'validated_constructor_source'if event['token']in transferred else None)
        else:weak[key]=dict(point=event['point'])
    for row in ctor['bindings']:
        source=dict(record='constructor',token=row['token'])
        add(source,row['bytes'],None if row['aliases_source']else'deployment',None if row['aliases_source']else'constructor.'+row['site'])
    for event in ctor['events']:
        if event['operation']=='weak_release':weak[marker(dict(record='constructor',token=event['token']))]={}
    arrays={};prediction_source=None;prediction_payloads=None
    for event in caller:
        ordinal=event['ordinal'];kind=event['event']
        if kind=='array':
            source=dict(record='caller',ordinal=ordinal,field=event['component']);add(source,event['bytes'],'deployment',event['component']);arrays[event['token']]=source
        elif kind=='weak_release':weak[marker(arrays[event['token']])]=dict(caller_release_ordinal=ordinal)
        elif kind=='packet':
            candidates=[c for c in legacy['execution_buffers']['wire']['calls']if c['op']=='encode_'+event['kind']and c['tick']==event['tick']
                        and c['node_id']==event['node']and hashlib.sha256(bytes.fromhex(c['packet_hex'])).hexdigest()==event['sha256']]
            if len(candidates)!=1:_fail('packet exact producer is not unique')
            producer=(dict(record='wire_call',ordinal=candidates[0]['call_ordinal']),event['kind']+'_packet_u8')
            add(dict(record='caller',ordinal=ordinal,field=event['kind']),event['bytes'],'deployment',producer=producer)
            expected[marker(dict(record='caller',ordinal=ordinal,field=event['kind']))]['audit_transfer']=event['operation']=='audit_transfer'
        elif kind=='prediction':
            if event['operation']=='acquire':
                if prediction_source is not None:_fail('prediction source overwritten')
                prediction_source=dict(record='receiver_fusion',decision_tick=event['tick']);prediction_payloads=event['payloads']
            elif prediction_source is None or not _same(prediction_payloads,event['payloads']):_fail('held prediction source differs')
            fields={'mean_logits':'mean_f64','probabilities':'probabilities_f64','probability_codes':'codes_u8'}
            for name,payload in event['payloads'].items():
                add(dict(record='caller',ordinal=ordinal,field=name),payload['bytes'],'deployment',
                    producer=(prediction_source,fields[name]))
                expected[marker(dict(record='caller',ordinal=ordinal,field=name))]['audit_transfer']=event['operation']=='audit_transfer'
            if event['operation']=='audit_transfer':prediction_source=None;prediction_payloads=None
    for call in legacy['execution_buffers']['kernel']['calls']:
        add(dict(record='kernel_return',ordinal=call['ordinal']),40,'deployment',
            producer=(dict(record='kernel_call',ordinal=call['ordinal'],kind=call['kind'],node=call['node']),'returned_output_i32'))
    for event in legacy['execution_buffers']['caller_returns']['events']:
        if event['event']=='release':weak[marker(dict(record='kernel_return',ordinal=event['call_ordinal']))]={}
    frontend=core['frontend']
    for event in frontend['actor_row_events']:
        tick=event['tick'];add(dict(record='actor_row',tick=tick),288,'deployment','actor_row')
        for node in frontend['selected_nodes']:add(dict(record='frontend_feature',second=tick-1,node=node),32,'deployment','frontend_feature')
    if 'gate'in legacy['execution_buffers']:
        size=legacy['execution_buffers']['gate']['reserved_workspace_bytes_total']//9
        for node in range(9):add(dict(record='gate_workspace',node=node),size,'workspace','gate_workspace')
    # Constructor aliases bind the exact validating ndarray, not a matching hash.
    models={kind:[c for c in v['calls']if c['site']==kind+'_model_validation']for kind in('affine','mlp')}
    if core['frontend']['mode']=='PRESTIMULUS_FULL':models['mlp']=models['mlp'][2:]
    at=0
    for item in legacy['execution_buffers']['kernel_setup']['per_instance']:
        call=models[item['kind']].pop(0)
        for field in(('weights','bias')if item['kind']=='affine'else('w1','b1','w2','b2')):
            row=ctor['bindings'][at];spec=expected[marker(dict(record='constructor',token=at))]
            if row['aliases_source']:
                descriptor=next(e['result']for e in call['events']if e['name']==field)
                spec['producer']=('binding',dict(record='validation_storage',token=descriptor['storage_token']))
            else:spec['producer']=(dict(record='kernel_setup',kind=item['kind'],node=item['node']),'model_contiguous_'+field)
            at+=1
    return expected,weak


def validate_owner_sources(core,sidecar,legacy,*,reference_core,original_rows):
    """References are authenticated by the campaign's frozen-index boundary."""
    if not _same(core,reference_core):_fail('execution differs from authenticated prior actual core')
    required={'schema','timeline_sha256','namespaces','buffer_events','bindings','source_releases','missing_borrowed','complete_owner_coverage','scope'}
    if type(sidecar)is not dict or set(sidecar)!=required or sidecar['schema']!='autorole.gas-owner-source-witnesses.v2'or sidecar['complete_owner_coverage']is not False:_fail('witness schema or missing read-identity protocol')
    namespaces={n['identity']:n['source']for n in sidecar['namespaces']}
    for missing in sidecar['missing_borrowed']:
        source=namespaces.get(missing.get('namespace'))
        if not source or source['record']!='cache_l1'or missing.get('field')!='previous_i8_borrowed'or missing.get('bytes')!=32:_fail('unresolved borrowed object identity')
    timeline=core['timeline'];raw=json.dumps(timeline,sort_keys=True,separators=(',',':')).encode()
    if hashlib.sha256(raw).hexdigest()!=sidecar['timeline_sha256']:_fail('timeline witness digest differs')
    replay=validate_joined_timeline(timeline,expected_rows_per_bin=next(iter(core['frontend']['sample_rows_per_selected_node'].values())),byte_frontend=core['frontend'])
    row_replay=validate_joined_row_owners(timeline,core['frontend'],original_rows=original_rows)
    clock_events=_clocks(timeline);allocations={e['token']:(clock,e)for clock,e in clock_events.items()if e['op']=='allocate'}
    releases={e['token']:(clock,e)for clock,e in clock_events.items()if e['op']=='release'}
    buffers=validate_buffer_sources(sidecar,legacy,clock_events=clock_events)
    if buffers['row_adapter_namespaces']!=row_replay['row_count']:_fail('adapter source namespace multiplicity')
    expected,weak=_expectations(core,legacy);bindings={};requirements={};alias_checks=0;alias_requests=[];last_binding_clock=-1
    def require(token,size,domain,role=None):
        if type(token)is not int or token not in allocations:_fail('source references missing owner')
        allocation=allocations[token][1]
        if allocation['bytes']<size or(domain is not None and allocation['domain']!=domain)or(role is not None and allocation['role']!=role):_fail('source owner capacity/domain/role')
        requirements.setdefault(token,[]).append(domain)
    for item in buffers['requirements']:
        require(item['token'],item['bytes'],item['domain'],item['role'])
    for item in sidecar['bindings']:
        if type(item)is not dict or set(item)!={'source','token','view_bytes','clock'}or type(item['clock'])is not int:_fail('binding schema')
        if item['clock']<last_binding_clock:_fail('source binding clock order differs')
        last_binding_clock=item['clock']
        key=marker(item['source'])
        if key not in expected or key in bindings:_fail('binding source bijection')
        token=item['token'];spec=expected[key];require(token,spec['size'],spec['domain'],spec['role'])
        if type(item['view_bytes'])is not int or item['view_bytes']>allocations[token][1]['bytes']or item['view_bytes']<0:_fail('source view capacity')
        if allocations[token][0]>item['clock']or releases.get(token,(10**30,))[0]<item['clock']and releases[token][1]['kind']!='audit_transfer':_fail('source binding outside production lifetime')
        role=allocations[token][1]['role']
        record=item['source']['record']
        if(record=='validation_storage'and role in{'validation_payload','validated_constructor_source'})or record in{'frontend_feature','actor_row'}or(record=='constructor'and spec['domain']=='deployment'):
            if item['clock']!=allocations[token][0]:_fail('first source observation differs from owner production')
        if spec.get('audit_transfer'):
            if token not in releases or releases[token][0]>item['clock']or releases[token][1]['kind']!='audit_transfer':_fail('production audit transfer source differs')
        if spec['producer']is not None:
            alias_requests.append((token,spec['producer']))
        bindings[key]=item
    if set(bindings)!=set(expected):_fail('expected binding omitted')
    for event in legacy['ownership_execution']['caller']['events']:
        if event.get('operation')!='audit_transfer'or event['event']not in{'packet','prediction'}:continue
        names=[event['kind']]if event['event']=='packet'else['mean_logits','probabilities','probability_codes']
        batch=[bindings[marker(dict(record='caller',ordinal=event['ordinal'],field=name))]for name in names]
        clocks=[b['clock']for b in batch];release_clocks=[releases[b['token']][0]for b in batch]
        if len(set(clocks))!=1 or release_clocks!=list(range(clocks[0]-len(batch)+1,clocks[0]+1)):_fail('production transfer batch order differs')
    for record,sequence in[
        ('validation_storage',[e['token']for e in core['validation']['storage_events']if e['operation']=='observe_storage']),
        ('constructor',list(range(len(core['constructors']['bindings'])))),
        ('kernel_return',list(range(len(legacy['execution_buffers']['kernel']['calls'])))),
    ]:
        observed=[b['source'].get('token',b['source'].get('ordinal'))for b in sidecar['bindings']if b['source']['record']==record]
        if observed!=sequence:_fail('first source-observation order differs')
    begins={e['ordinal']:clock for clock,e in clock_events.items()if e['op']=='validation_begin'}
    ends={e['ordinal']:clock for clock,e in clock_events.items()if e['op']=='validation_end'}
    point_to_call={};point=0
    for call in core['validation']['calls']:
        for _ in call['events']:point_to_call[point]=call['ordinal'];point+=1
    for event in core['validation']['storage_events']:
        if event['operation']!='observe_storage':continue
        item=bindings[marker(dict(record='validation_storage',token=event['token']))];ordinal=point_to_call[event['point']]
        if not begins[ordinal]<=item['clock']<ends[ordinal]:_fail('validation storage/call interval differs')
    for token,(source,field)in alias_requests:
        producer=bindings.get(marker(field),{}).get('token')if source=='binding'else buffers['source_field_tokens'].get(marker(source),{}).get(field)
        if token!=producer:_fail('exact producer alias differs')
        alias_checks+=1
    borrowed,persistent_borrowed=_borrowed_reads(sidecar,legacy,buffers,bindings)
    kernel_validations=[c for c in core['validation']['calls']if c['site']=='kernel_input_validation']
    for call,schedule in zip(kernel_validations,legacy['execution_buffers']['kernel_action_schedule']):
        token=call['events'][0]['result']['storage_token'];tick=20 if core['frontend']['mode']=='PRESTIMULUS_FULL'else schedule['tick']
        if bindings[marker(dict(record='validation_storage',token=token))]['token']!=bindings[marker(dict(record='actor_row',tick=tick))]['token']:_fail('kernel source does not alias actual actor row')
    # A borrowed validator/constructor must be the same concrete storage source,
    # or an external owner. It cannot reclassify a produced array as external.
    for token,domains in requirements.items():
        if all(d is None for d in domains)and allocations[token][1]['domain']!='external':_fail('borrowed root lacks independent producer')
    if set(requirements)!=set(allocations):_fail('global owner lacks external source explanation')
    # Canonical source order also disambiguates equal-size frontend/caller owners.
    feature_order=[];row_order=[];array_order=[]
    transfers={e['tick']:clock for clock,e in clock_events.items()if e['op']=='boundary'and e.get('name')=='actor_row_transfer'}
    for event in core['frontend']['actor_row_events']:
        tick=event['tick'];row_order.append(allocations[bindings[marker(dict(record='actor_row',tick=tick))]['token']][0])
        for node in core['frontend']['selected_nodes']:
            token=bindings[marker(dict(record='frontend_feature',second=tick-1,node=node))]['token'];start=allocations[token][0]
            feature_order.append(start)
            end=releases.get(token,(None,))[0]
            transfer=transfers.get(tick)
            if end is None or not start<row_order[-1]<end<=transfer:_fail('feature copy/release phase differs')
    for event in legacy['ownership_execution']['caller']['events']:
        if event['event']=='array':array_order.append(allocations[bindings[marker(dict(record='caller',ordinal=event['ordinal'],field=event['component']))]['token']][0])
    for values in(feature_order,row_order,array_order):
        if values!=sorted(set(values)):_fail('same-size source owner order/swap differs')
    observed_weak={}
    for item in sidecar['source_releases']:
        if type(item)is not dict or set(item)!={'source','token','clock','metadata'}or type(item['clock'])is not int:_fail('weak source schema')
        key=marker(item['source'])
        if key not in weak or key in observed_weak or not _same(item['metadata'],weak[key])or item['token']!=bindings[key]['token']:_fail('weak source identity/metadata')
        token=item['token']
        if token not in releases:_fail('weak source missing timeline release')
        clock,event=releases[token]
        if event['kind']=='audit_transfer':
            if clock>item['clock']:_fail('audit retention released before production transfer')
        elif event['kind']!='weak_array_release'or clock not in(item['clock'],item['clock']+1):_fail('weak release callback order differs')
        observed_weak[key]=item
    if set(observed_weak)!=set(weak):_fail('expected weak source release omitted')
    for token,last in buffers['last_use_clock_by_token'].items():
        if int(token)in releases and releases[int(token)][0]<=last:_fail('consumer occurs after release')
    return dict(schema='autorole.gas-source-owner-coverage.v1',complete_named_owner_coverage=True,
        complete_deployment_owner_coverage=True,source_adapter_peak_complete=False,
        global_owners=len(allocations),explained_global_owners=len(requirements),external_source_bindings=len(bindings),
        exact_producer_alias_checks=alias_checks,weak_release_sources=len(weak),source_buffer_groups=buffers['namespace_count'],
        exact_borrowed_read_checks=borrowed,persistent_cache_read_sources=persistent_borrowed,
        source_buffer_events=buffers['source_event_count'],row_recipe=row_replay,peak=replay['peak'],
        authenticated_prior_actual_timeline_anchor_required=True,full17axis_admitted=False,native_admission=False,
        scope='deployment/workspace owner coverage; separate source marker copies and offline evaluator peak remain partial; not physical memory or broad API admission')
