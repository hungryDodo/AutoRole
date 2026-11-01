"""Caller lifetime evidence is bound to C results, not a completion flag."""
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import weakref

import numpy as np
import pytest

from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_evaluation import trial_metrics
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_training import initialize, export


@pytest.fixture(scope='module')
def evidence(tmp_path_factory):
    if shutil.which('cc') is None:
        pytest.skip('C compiler unavailable')
    root = Path(__file__).resolve().parents[1]
    library = tmp_path_factory.mktemp('caller_validation')/'combined.so'
    subprocess.run(['cc', '-std=c11', '-shared', '-fPIC',
                    str(root/'src/autorole/models/gas_incremental.c'),
                    str(root/'src/autorole/models/gas_gate.c'), '-o', str(library)],
                   check=True, timeout=10)
    cheap = export('cheap', initialize('cheap', 0)['params'])
    full = export('full', initialize('full', 0)['params'])
    bins = ((s, {n: [['100']*8 for _ in range(90)] for n in range(9)}) for s in range(21))
    trace = rollout_streamed_policy(bins, cheap, full, mode='CONTEXT_ONLY',
                                   kernel_library=load_gas_incremental(library))
    work = trial_metrics(np.stack([r['receiver_prediction']['mean_logits'] for r in trace['ticks']]),
                         0, retain_work=True)['work_record']
    binding = dict(arm='CONTEXT_ONLY', seed=0, trial_id='generated_caller_validation')
    report = cost_report_from_rollout(trace, binding=binding, version=5, evaluation_record=work)
    return trace, report, work, binding


def test_actual_releases_are_bound_but_full_pipeline_stays_incomplete(evidence):
    trace, report, work, binding = evidence
    assert validate_cost_report(report) == report
    summary = report['execution_buffer_summary']['caller_returns']
    assert summary['model_return_count'] == 9
    assert summary['weak_observed_model_return_peak_bytes'] == 40
    assert summary['end_live_model_return_bytes'] == 0
    assert report['coverage']['missing_required_components'] == ['buffer_reads_writes_bytes', 'peak_live_buffers']
    # Existing bridge copies already charge the returned arrays' writes.
    old = deepcopy(trace); old.pop('caller_return_execution_record')
    baseline = cost_report_from_rollout(old, binding=binding, version=5, evaluation_record=work)
    for name in report['axes']:
        assert report['axes'][name]['value'] == baseline['axes'][name]['value']
    assert 'caller_returns' not in baseline['execution_buffers']


def test_hash_release_order_and_numeric_types_cannot_be_forged(evidence):
    report = evidence[1]
    mutations = [
        lambda r: r['events'][1].__setitem__('output_sha256', '0'*64),
        lambda r: r['events'][0].__setitem__('live_bytes', 40),
        lambda r: r['events'][0].__setitem__('call_ordinal', False),
        lambda r: r['events'][3].__setitem__('event', 'allocation'),
        lambda r: r['totals'].__setitem__('end_live_bytes', 40),
        lambda r: r['totals'].__setitem__('peak_live_bytes', 0),
    ]
    for mutate in mutations:
        bad = deepcopy(report); mutate(bad['execution_buffers']['caller_returns'])
        with pytest.raises(ValueError, match='caller return'):
            validate_cost_report(bad)


def test_orphan_caller_record_is_rejected(evidence):
    trace, _, work, binding = evidence
    bad = deepcopy(trace); bad.pop('kernel_execution_record')
    with pytest.raises(ValueError, match='caller return evidence'):
        cost_report_from_rollout(bad, binding=binding, version=5, evaluation_record=work)


def test_owned_streamed_input_row_is_released_before_fusion(monkeypatch):
    from autorole.models.gas_deployment import _ReadoutStream
    from autorole.data.gas_wire import ReceiverCache
    original_next, original_fuse = _ReadoutStream.__next__, ReceiverCache.fuse
    rows, observations = [], []
    def next_row(self):
        row = original_next(self); rows.append(weakref.ref(row)); return row
    def fuse(self, **kwargs):
        observations.append([row() is not None for row in rows])
        return original_fuse(self, **kwargs)
    monkeypatch.setattr(_ReadoutStream, '__next__', next_row)
    monkeypatch.setattr(ReceiverCache, 'fuse', fuse)
    cheap = export('cheap', initialize('cheap', 0)['params'])
    full = export('full', initialize('full', 0)['params'])
    bins = ((s, {n: [['100']*8 for _ in range(90)] for n in range(9)}) for s in range(21))
    rollout_streamed_policy(bins, cheap, full, mode='CONTEXT_ONLY')
    assert observations == [[False]]
