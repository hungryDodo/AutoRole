"""Bind constructor payload events to actual kernel instances and reset states."""
from copy import deepcopy
import hashlib
import re

from .gas_caller_validation import _same


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _instance(record, kind):
    model, state, workspace = (360, 72, 80) if kind == 'affine' else (1516, 232, 368)
    fields = {'weights': 320, 'bias': 40} if kind == 'affine' else {'w1': 1024, 'b1': 128, 'w2': 320, 'b2': 40, 'hidden_multiplier_q30': 4}
    if not isinstance(record, dict):
        raise ValueError('kernel setup instance must be a mapping')
    bridge = record.get('bridge_buffers')
    if not isinstance(bridge, dict) or not isinstance(bridge.get('events'), list):
        raise ValueError('kernel setup lacks actual payload events')
    actual = bridge['events']; events = []; copied = []
    def event(op, component, size): events.append(dict(op=op, component=component, bytes=size))
    event('allocate', 'ctypes_model', model); event('zero', 'ctypes_model', model)
    for field, size in fields.items():
        temporary = f'model_contiguous_{field}'
        source = f'model_source_{field}'
        is_copy = len(actual) > len(events) and actual[len(events)] == dict(op='allocate', component=temporary, bytes=size)
        if is_copy:
            copied.append(size)
            event('allocate', temporary, size); event('read', source, size); event('write', temporary, size)
            source = temporary
        event('read', source, size); event('write', f'ctypes_model_{field}', size)
        if is_copy: event('release', temporary, size)
    for name, size in [('ctypes_state', state), ('ctypes_workspace', workspace)]:
        event('allocate', name, size); event('zero', name, size)
    snapshots = record.get('snapshots')
    if not isinstance(snapshots, dict) or set(snapshots) != {'model_sha256', 'state_sha256', 'workspace_sha256', 'model_field_sha256'}:
        raise ValueError('kernel setup snapshot schema differs')
    field_hashes = snapshots['model_field_sha256']
    if not isinstance(field_hashes, dict) or set(field_hashes) != set(fields) or not all(_sha(v) for v in field_hashes.values()) or not _sha(snapshots['model_sha256']):
        raise ValueError('kernel setup model hashes differ')
    reset_state = bytes([128])*32+(bytes(40) if kind == 'affine' else bytes(128)+bytes([128])*32+bytes(40))
    expected_snapshots = dict(model_sha256=snapshots['model_sha256'], model_field_sha256=field_hashes,
                              state_sha256=hashlib.sha256(reset_state).hexdigest(),
                              workspace_sha256=hashlib.sha256(bytes(workspace)).hexdigest())
    c_traffic = dict(model_read_bytes=model, input_read_bytes=0, state_read_bytes=0, state_write_bytes=state,
                     workspace_read_bytes=0, workspace_write_bytes=0, caller_output_write_bytes=0)
    expected_bridge = dict(schema='autorole.gas-kernel-setup-buffers.v1', events=events,
                           peak_payload_bytes=max(model+state+workspace, model+max(copied, default=0)),
                           logical_read_bytes=model+sum(copied), logical_write_bytes=2*model+state+workspace+sum(copied),
                           reserved_at_end_bytes=model+state+workspace,
                           reserved_components=dict(ctypes_model=model, ctypes_state=state, ctypes_workspace=workspace),
                           scope='named ctypes model/state/workspace payload construction; excludes ABI padding, telemetry and physical RAM')
    expected = dict(schema='autorole.gas-kernel-setup.v1', kind=kind, origin='constructor', reset_index=0,
                    c_payload_traffic=c_traffic, bridge_buffers=expected_bridge, snapshots=expected_snapshots,
                    scope='explicit ctypes construction/reset payloads and observed C validation/reset source-value accesses; not physical RAM',
                    excludes='host validator internals/conversions not explicitly copied, ABI padding, telemetry/counters, infer traffic, Python/NumPy internals, stack/allocator/cache/machine loads')
    if not _same(record, expected):
        raise ValueError('kernel setup payload/hash/reset inventory does not replay')
    return dict(traffic=model+state+expected_bridge['logical_read_bytes']+expected_bridge['logical_write_bytes'],
                model=model, state=state, workspace=workspace, temporary_peak=max(copied, default=0),
                instance_peak=expected_bridge['peak_payload_bytes'])


def validate_kernel_setup(record, raw, kernel):
    if not isinstance(record, dict) or set(record) != {'schema', 'mode', 'input_feature_sha256', 'library', 'per_instance', 'scope', 'excludes'}:
        raise ValueError('kernel setup execution schema differs')
    identities = [(row['kind'], row['node']) for row in kernel['per_instance']]
    if not isinstance(record['per_instance'], list) or [(row.get('kind'), row.get('node')) for row in record['per_instance']] != identities:
        raise ValueError('kernel setup multiplicities differ from actual C instances')
    normalized = []; summaries = []; shared_models = {}
    for identity, item in zip(identities, record['per_instance']):
        expected_item = dict(kind=identity[0], node=identity[1], setup=item.get('setup'))
        if not _same(item, expected_item): raise ValueError('kernel setup instance identity differs')
        summaries.append(_instance(item['setup'], identity[0])); normalized.append(deepcopy(item))
        binding = {key: item['setup']['snapshots'][key] for key in ('model_sha256', 'model_field_sha256')}
        if identity[0] in shared_models and binding != shared_models[identity[0]]:
            raise ValueError('kernel setup model differs across shared-model nodes')
        shared_models[identity[0]] = binding
    expected = dict(schema='autorole.gas-kernel-setup-execution.v1', mode=raw['mode'], input_feature_sha256=raw['input_feature_sha256'],
                    library=kernel['library'], per_instance=normalized,
                    scope='once-per-trial shared-kernel constructors at actual model/state/workspace sites',
                    excludes='gate/frontend/receiver construction, host validation internals, raw parser, telemetry and physical RAM')
    if not _same(record, expected): raise ValueError('kernel setup binding differs from actual C library/trial')
    return deepcopy(record), dict(additional_setup_traffic_bytes=sum(row['traffic'] for row in summaries),
                                 constructor_instances=len(summaries), model_payload_bytes=sum(row['model'] for row in summaries),
                                 state_payload_bytes=sum(row['state'] for row in summaries), workspace_payload_bytes=sum(row['workspace'] for row in summaries),
                                 temporary_materialization_peak_bytes=max((row['temporary_peak'] for row in summaries), default=0),
                                 per_instance_named_setup_peak_bytes=max((row['instance_peak'] for row in summaries), default=0),
                                 scope='actual once-per-instance constructor payloads; model/state capacity already separate, no total setup or physical RAM claim')
