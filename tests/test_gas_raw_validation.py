"""Raw evidence binds consumed inputs and feature values without closing opaque work."""
from copy import deepcopy
import numpy as np
import pytest

from autorole.models.gas_costs import cost_report_from_rollout,validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_evaluation import trial_metrics
from autorole.models.gas_training import export,initialize


def _plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return{k:_plain(x)for k,x in v.items()}
    if isinstance(v,(list,tuple)):return[_plain(x)for x in v]
    return v


@pytest.fixture(scope='module')
def evidence():
    cheap=export('cheap',initialize('cheap',0)['params']);full=export('full',initialize('full',0)['params'])
    def bins(token='100'):
        return((s,{n:[[token]*8 for _ in range(90)]for n in range(9)})for s in range(21))
    plain=rollout_streamed_policy(bins(),cheap,full,mode='CONTEXT_ONLY')
    observed=rollout_streamed_policy(bins(),cheap,full,mode='CONTEXT_ONLY',observe_raw_payloads=True)
    unicode=rollout_streamed_policy(bins('١٠٠'),cheap,full,mode='CONTEXT_ONLY',observe_raw_payloads=True)
    work=trial_metrics(np.stack([r['receiver_prediction']['mean_logits']for r in observed['ticks']]),0,retain_work=True)['work_record']
    kwargs=dict(binding=dict(arm='CONTEXT_ONLY',seed=0,trial_id='generated_raw'),version=5,evaluation_record=work)
    return plain,observed,cost_report_from_rollout(observed,**kwargs),cost_report_from_rollout(plain,**kwargs),cost_report_from_rollout(unicode,**kwargs)


def test_raw_observation_preserves_all_default_results_and_counters(evidence):
    plain,observed,*_=evidence
    assert _plain({k:v for k,v in observed.items()if k!='raw_payload_execution_record'})==_plain(plain)
    assert 'raw_payload_execution_record'not in plain


def test_literal_ascii_digest_surface_traffic_is_additional_but_incomplete(evidence):
    actual,baseline=evidence[2:4]
    assert validate_cost_report(actual)==actual
    # 8*3 coefficient digits; JSON length55 at seconds0..9 and56 at10..20.
    expected=9*90*(10*(8*(4*3+16)+24+6*55+2)+11*(8*(4*3+16)+24+6*56+2))
    assert expected==9919260
    assert actual['raw_payload_summary']['additional_raw_traffic_bytes']==expected
    assert actual['axes']['buffer_reads_writes_bytes']['value']-baseline['axes']['buffer_reads_writes_bytes']['value']==expected
    assert actual['raw_payload_summary']['feature_digest_reconstructed']is True
    assert actual['coverage']['missing_required_components']==['buffer_reads_writes_bytes','peak_live_buffers']


def test_tampered_raw_clocks_channels_frames_and_values_are_rejected(evidence):
    report=evidence[2]
    mutations=[lambda r:r['groups'].pop(),lambda r:r['groups'][0].__setitem__('samples',True),
               lambda r:r['groups'][0]['normalization_histogram'][0].__setitem__('frame_bytes',0),
               lambda r:r['groups'][0]['parser_signature_histogram'][0].__setitem__('count',1),
               lambda r:r['groups'][-1]['parsed_channel_sums_i64'].__setitem__(0,18000000000),
               lambda r:r.__setitem__('features_sha256','0'*64)]
    for mutate in mutations:
        bad=deepcopy(report);mutate(bad['raw_payload_execution'])
        with pytest.raises(ValueError,match='raw payload'):validate_cost_report(bad)


def test_unicode_numeric_tokens_remain_accepted_with_missing_storage_width(evidence):
    report=evidence[4]
    assert validate_cost_report(report)==report
    assert report['raw_payload_summary']['nonascii_storage_width_missing']is True
    assert report['coverage']['complete']is False


def test_invalid_observer_flag_does_not_consume_source():
    class Poison:
        def __iter__(self):raise AssertionError('source consumed')
    cheap=export('cheap',initialize('cheap',0)['params']);full=export('full',initialize('full',0)['params'])
    with pytest.raises(ValueError,match='observe_raw_payloads'):
        rollout_streamed_policy(Poison(),cheap,full,mode='CHEAP',observe_raw_payloads=1)
