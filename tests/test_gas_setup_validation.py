"""Constructor evidence must be paid once and bound to the actual shared instances."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_evaluation import trial_metrics
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_training import initialize, export


@pytest.fixture(scope='module')
def report(tmp_path_factory):
    if shutil.which('cc') is None: pytest.skip('C compiler unavailable')
    root = Path(__file__).resolve().parents[1]; lib = tmp_path_factory.mktemp('setup_validation')/'combined.so'
    subprocess.run(['cc','-std=c11','-shared','-fPIC',str(root/'src/autorole/models/gas_incremental.c'),str(root/'src/autorole/models/gas_gate.c'),'-o',str(lib)], check=True, timeout=10)
    cheap = export('cheap', initialize('cheap', 0)['params']); full = export('full', initialize('full', 0)['params'])
    bins = ((s,{n:[['100']*8 for _ in range(90)]for n in range(9)})for s in range(21))
    trace = rollout_streamed_policy(bins, cheap, full, mode='CONTEXT_ONLY', kernel_library=load_gas_incremental(lib))
    work = trial_metrics(np.stack([r['receiver_prediction']['mean_logits']for r in trace['ticks']]),0,retain_work=True)['work_record']
    kwargs = dict(binding=dict(arm='CONTEXT_ONLY',seed=0,trial_id='generated_setup'),version=5,evaluation_record=work)
    actual = cost_report_from_rollout(trace, **kwargs)
    old = deepcopy(trace); old.pop('kernel_setup_execution_record')
    baseline = cost_report_from_rollout(old, **kwargs)
    return trace, actual, baseline, cheap, kwargs


def test_once_per_trial_setup_is_paid_and_actual_model_fields_match(report):
    trace, actual, baseline, model, _ = report
    assert validate_cost_report(actual) == actual
    setup = actual['execution_buffer_summary']['kernel_setup']
    assert setup['constructor_instances'] == 9
    assert setup['additional_setup_traffic_bytes'] == 9*(4*360+2*72+80)
    assert actual['axes']['buffer_reads_writes_bytes']['value']-baseline['axes']['buffer_reads_writes_bytes']['value'] == setup['additional_setup_traffic_bytes']
    assert actual['coverage']['missing_required_components'] == ['buffer_reads_writes_bytes','peak_live_buffers']
    for item in trace['kernel_setup_execution_record']['per_instance']:
        hashes = item['setup']['snapshots']['model_field_sha256']
        assert hashes['weights'] == hashlib.sha256(model['W'].tobytes()).hexdigest()
        assert hashes['bias'] == hashlib.sha256(model['bias'].tobytes()).hexdigest()


def test_reset_traffic_and_actual_instance_count_cannot_be_relabelled(report):
    actual = report[1]
    mutations = [
        lambda r: r['per_instance'].pop(),
        lambda r: r['per_instance'][0]['setup']['c_payload_traffic'].__setitem__('state_write_bytes',0),
        lambda r: r['per_instance'][0]['setup'].__setitem__('reset_index',False),
        lambda r: r['per_instance'][0]['setup'].__setitem__('origin','reset'),
        lambda r: r['per_instance'][0]['setup']['bridge_buffers']['events'].reverse(),
        lambda r: r['per_instance'][0]['setup']['snapshots'].__setitem__('state_sha256','0'*64),
        lambda r: r['per_instance'][0]['setup']['snapshots']['model_field_sha256'].__setitem__('weights','0'*64),
    ]
    for mutate in mutations:
        bad = deepcopy(actual); mutate(bad['execution_buffers']['kernel_setup'])
        with pytest.raises(ValueError,match='kernel setup'): validate_cost_report(bad)


def test_legacy_report_without_optional_setup_keeps_prior_values(report):
    actual, baseline = report[1:3]
    assert validate_cost_report(baseline) == baseline
    for name in actual['axes']:
        if name != 'buffer_reads_writes_bytes': assert actual['axes'][name]['value'] == baseline['axes'][name]['value']
    assert 'kernel_setup' not in baseline['execution_buffers']
