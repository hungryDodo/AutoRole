"""Bind finite constructor/validator witnesses to immutable actor evidence.

Hashes come from validated C setup and caller records, not from the witness
being checked. This is not source-complete owner timeline admission.
"""
import hashlib
from collections import Counter
import numpy as np
from .gas_constructor_lifetimes import validate_constructor_lifetimes
from .gas_validation_replay import validate_validation_payloads
from .gas_caller_validation import _same

_SPECS = {
    'affine': [('weights', '|i1', (32, 10)), ('bias', '<i4', (10,))],
    'mlp': [('w1', '|i1', (32, 32)), ('b1', '<i4', (32,)),
            ('w2', '|i1', (32, 10)), ('b2', '<i4', (10,))],
}

def _fail(message): raise ValueError('joined source binding: ' + message)

def _payload(value, dtype, shape, digest):
    if type(value) is not dict or value.get('dtype') != dtype or value.get('shape') != list(shape):
        _fail('source dtype/shape differs')
    try: raw = bytes.fromhex(value['hex'])
    except (KeyError, TypeError, ValueError): _fail('source payload differs')
    if len(raw) != np.dtype(dtype).itemsize * int(np.prod(shape)) or hashlib.sha256(raw).hexdigest() != digest:
        _fail('external source hash differs')
    return np.frombuffer(raw, dtype=dtype).reshape(shape)

def _models(legacy): return legacy['execution_buffers']['kernel_setup']['per_instance']

def _constructors(data, legacy):
    observed = data['constructors']['bindings']; at = 0; expected = []
    for item in _models(legacy):
        setup = item['setup']; fields = setup['snapshots']['model_field_sha256']
        copies = {e['component'] for e in setup['bridge_buffers']['events'] if e['op'] == 'allocate'}
        for field, dtype, shape in _SPECS[item['kind']]:
            if at >= len(observed): _fail('constructor binding omitted')
            value = _payload(observed[at], dtype, shape, fields[field])
            expected.append(('model_contiguous_copy', field, value, 'model_contiguous_' + field not in copies)); at += 1
    for item in legacy['ownership_execution']['beliefs']:
        events = item['initialization']['resets'][0]['events']
        value = np.frombuffer(bytes.fromhex(events[0]['snapshot_hex']), dtype=np.uint8)
        expected.append(('belief_initial_codes', 'initial_codes', value, False))
    summary = validate_constructor_lifetimes(data['constructors'], expected_bindings=expected)
    if summary['unreleased_produced_arrays']: _fail('constructor producer remains live')
    wanted = Counter(('constructor.' + site, value.nbytes, 'deployment') for site, _, value, alias in expected if not alias)
    allocations = [e for e in data['timeline']['events'] if e.get('op') == 'allocate' and e.get('role', '').startswith('constructor.') and e.get('domain') != 'external']
    if Counter((e['role'], e['bytes'], e['domain']) for e in allocations) != wanted:
        _fail('constructor timeline owner differs')
    for allocation in allocations:
        token = allocation['token']; events = data['timeline']['events']; start = events.index(allocation)
        releases = [(i,e) for i,e in enumerate(events) if e.get('op') == 'release' and e.get('token') == token]
        if len(releases) != 1 or releases[0][0] <= start or releases[0][1]['kind'] != 'weak_array_release':
            _fail('constructor weak last-use differs')
    return dict(**summary, produced_timeline_owners=len(allocations), model_values_bound_to='validated C setup field hashes',
                belief_values_bound_to='validated constructor initialization snapshots', existing_traffic_recharged=False)

def _site_counts(legacy):
    mode = legacy['raw_rollout_counters']['mode']; execution = legacy['execution_buffers']
    instances = execution['kernel']['per_instance']; once = mode in {'CONTEXT_ONLY', 'CONTEXT_ONLY_FULL', 'PRESTIMULUS_FULL'}
    counts = dict(kernel_input_validation=len(execution['kernel']['calls']),
                  current_row_validation=0 if mode == 'PRESTIMULUS_FULL' else 1 if once else 60,
                  receiver_probability_validation=len(execution['receiver']['fusions']), receiver_scale_validation=1,
                  gate_model_validation=int(mode in {'LOCAL_EXIT', 'DIRECT_CONTEXT_H1', 'HELD_CONTEXT_H8'}),
                  affine_model_validation=sum(row['kind'] == 'affine' for row in instances),
                  mlp_model_validation=sum(row['kind'] == 'mlp' for row in instances) + 2 * int(mode == 'PRESTIMULUS_FULL'),
                  prestimulus_row_validation=int(mode == 'PRESTIMULUS_FULL'))
    return {k:v for k,v in counts.items() if v}

def _array_result(call, name):
    items = [e['result'] for e in call['events'] if e['name'] == name]
    if len(items) != 1 or items[0].get('kind') != 'array': _fail('named validator result differs')
    return items[0]

def _root_representation(call, expected_sequence=None):
    """Bind this qualified actor's array/list source, not only its values."""
    for event in call['events']:
        if event['op'] != 'asarray': continue
        if expected_sequence is None:
            if event['result_aliases_operand'] is not True or not _same(event['operands'], [event['result']]):
                _fail('qualified ndarray root identity differs')
        elif event['result_aliases_operand'] is not False or not _same(event['operands'], [expected_sequence]):
            _fail('qualified list root representation differs')

def _validation(data, legacy):
    record = data['validation']; replay = validate_validation_payloads(record, expected_site_counts=_site_counts(legacy))
    if replay['residuals'] or any(c['outcome'] != 'returned' for c in record['calls']): _fail('accepted validation path differs')
    bysite = {}
    for call in record['calls']: bysite.setdefault(call['site'], []).append(call)
    execution = legacy['execution_buffers']; bindings = []
    for call in record['calls']:
        if call['site'] == 'receiver_scale_validation':
            values = execution['wire']['receiver_branch_scales_f64']
            root = dict(kind='python_sequence', type='list', values=[dict(kind='python_scalar', type='float', value=float(x).hex()) for x in values])
            _root_representation(call, root)
        elif call['site'] == 'gate_model_validation':
            values = execution['gate']['model_threshold_binding']['weights_i8']
            root = dict(kind='python_sequence', type='list', values=[dict(kind='python_scalar', type='int', value=x) for x in values])
            _root_representation(call, root)
            raw = np.asarray(values, dtype='<i8')
            _payload(_array_result(call, 'weights_raw'), '<i8', (30,), hashlib.sha256(raw.tobytes()).hexdigest())
            conversion = next(e for e in call['events'] if e['name'] == 'weights_i8')
            if conversion['result_aliases_operand'] is not False: _fail('gate constructor conversion alias differs')
        else: _root_representation(call)
    for kind, spec in _SPECS.items():
        models = [x for x in _models(legacy) if x['kind'] == kind]; expected = models
        if kind == 'mlp' and legacy['raw_rollout_counters']['mode'] == 'PRESTIMULUS_FULL': expected = models[:1] * 2 + models
        for call, model in zip(bysite.get(kind + '_model_validation', []), expected):
            for field, dtype, shape in spec:
                _payload(_array_result(call, field), dtype, shape, model['setup']['snapshots']['model_field_sha256'][field])
            if kind == 'mlp':
                product = next(e for e in call['events'] if e['name'] == 'product_mul')
                scalar = product['operands'][1]
                if scalar.get('kind') != 'numpy_scalar' or scalar.get('dtype') != '<i8': _fail('Q30 multiplier scalar differs')
                value = int.from_bytes(bytes.fromhex(scalar['hex']), 'little', signed=True)
                if not 0 < value < (1 << 31) or hashlib.sha256(value.to_bytes(4, 'little', signed=True)).hexdigest() != model['setup']['snapshots']['model_field_sha256']['hidden_multiplier_q30']:
                    _fail('Q30 multiplier external source differs')
            bindings.append(dict(call=call['ordinal'], source=f'kernel_setup.{kind}.{model["node"]}'))
    for call, kernel in zip(bysite['kernel_input_validation'], execution['kernel']['calls']):
        _payload(_array_result(call, 'codes'), '|i1', (32,), kernel['input_sha256'])
        bindings.append(dict(call=call['ordinal'], source='kernel.input.' + kernel['input_sha256']))
    rows = bysite.get('current_row_validation', bysite.get('prestimulus_row_validation', [])); digest = hashlib.sha256()
    for call in rows:
        value = _array_result(call, 'codes')
        if value['dtype'] != '|i1' or value['shape'] != [9, 32]: _fail('actor row validator shape differs')
        digest.update(bytes.fromhex(value['hex'])); bindings.append(dict(call=call['ordinal'], source='ordered_actor_feature_digest'))
    if digest.hexdigest() != legacy['raw_rollout_counters']['input_feature_sha256']: _fail('actor row source digest differs')
    predictions = [e for e in legacy['ownership_execution']['caller']['events'] if e['event'] == 'prediction' and e['operation'] == 'acquire']
    if len(predictions) != len(bysite['receiver_probability_validation']): _fail('probability source count differs')
    for call, prediction in zip(bysite['receiver_probability_validation'], predictions):
        _payload(_array_result(call, 'probabilities'), '<f8', (10,), prediction['payloads']['probabilities']['sha256'])
        bindings.append(dict(call=call['ordinal'], source=f'caller.prediction.{prediction["tick"]}'))
    scales = np.asarray(execution['wire']['receiver_branch_scales_f64'], dtype='<f8'); call = bysite['receiver_scale_validation'][0]
    _payload(_array_result(call, 'scales'), '<f8', (2,), hashlib.sha256(scales.tobytes()).hexdigest())
    bindings.append(dict(call=call['ordinal'], source='wire.receiver_branch_scales_f64'))
    if 'gate_model_validation' in bysite:
        call = bysite['gate_model_validation'][0]; weights = np.asarray(execution['gate']['model_threshold_binding']['weights_i8'], dtype=np.int8)
        _payload(_array_result(call, 'weights_i8'), '|i1', (30,), hashlib.sha256(weights.tobytes()).hexdigest())
        bindings.append(dict(call=call['ordinal'], source='gate.model_threshold_binding.weights_i8'))
    if sorted(x['call'] for x in bindings) != list(range(len(record['calls']))): _fail('validator source join is not a bijection')
    return dict(replay=replay, expected_site_counts=_site_counts(legacy), source_bindings=sorted(bindings,key=lambda x:x['call']),
                root_arrays_bound=True, all_calls_accepted=True)

def validate_joined_sources(data, legacy):
    """Require finite source joins; caller separately validates timeline and DAG."""
    if type(data) is not dict or set(data) != {'frontend', 'timeline', 'validation', 'constructors'}: _fail('data keys differ')
    return dict(schema='autorole.gas-joined-source-bindings.v1', constructors=_constructors(data,legacy),
                validation=_validation(data,legacy), complete_owner_schedule=False,
                remaining_missing=['source-complete expected-owner bijection and lifetime order'], complete_deployment_cost=False)
