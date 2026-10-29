"""Fixed source-free local observation, clock/reset, feature and scoring contracts."""
import io
import sys
from pathlib import Path
import numpy as np
import pytest
from autorole.data import daphnet_delivered as d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import replay_daphnet_delivered as replay
import run_daphnet_delivered as producer
import verify_daphnet_delivered as verifier
import json
import copy
import zipfile
import yaml
from contextlib import contextmanager

def rows(n):
    x=np.zeros((n,11),np.int64);x[:,0]=np.arange(n)*1000//64;x[:,10]=1
    for k in range(1,10):x[:,k]=np.arange(n)*k
    return x

def test_member_whitelist_before_any_source_access():
    assert d.member(3,3)=='dataset_fog_release/dataset/S03R03.txt'
    for s,r in [(7,1),(10,1),(4,2),(1,3),(True,1),(1,True),(1.0,1),(0,1)]:
        with pytest.raises(ValueError):d.member(s,r)

def test_original_int64_clock_values_and_rawindices_survive():
    x=rows(256);x[0,1]=2**25+1;b=io.BytesIO();np.savetxt(b,x,fmt='%d')
    y=d.parse_member(b.getvalue());assert y.dtype==np.int64 and np.array_equal(x,y)

def test_paid_warmup_endpoint_clock_and_label0_gap():
    x=rows(600);x[288:300,10]=0
    ix=d.window_index(x,1,1);w=ix['windows'];ep=ix['episodes']
    assert len(w)==4 and [a['start'] for a in w]==[0,32,300,332]
    assert [a['endpoint'] for a in w]==[255,287,555,587]
    assert [e['windows'] for e in ep]==[2,2]
    assert [e['warmup_samples'] for e in ep]==[224,224]
    assert [e['tail_samples'] for e in ep]==[0,12]
    assert all(a['source_clock']==int(x[a['endpoint'],0]) for a in w)
    assert [a['window'] for a in w]==[0,1,0,1]
    assert all('label' not in a for a in w)
    z=x.copy();z[:,10]=np.where(z[:,10]==0,0,2)
    assert d.window_index(z,1,1)==ix

@pytest.mark.parametrize('length',[1,223,224,255,256,287,288])
def test_short_and_terminal_acquisition_counts(length):
    ix=d.window_index(rows(length),1,1);e=ix['episodes'][0]
    T=max(0,(length-224)//32)
    assert len(ix['windows'])==T and e['samples']==length
    assert e['warmup_samples']+32*T+e['tail_samples']==length

def test_training_stride_resets_and_never_uses_class():
    ix=d.window_index(rows(800),1,1)
    assert [a['window'] for a in ix['windows'] if a['train_selected']]==[0,8,16]

def test_local_features_prefix_and_cheap_excludes_fft(monkeypatch):
    n=np.arange(256,dtype=np.float64);x=np.column_stack((n,2*n,-n));saved=x.copy()
    monkeypatch.setattr(np.fft,'rfft',lambda *a,**k:(_ for _ in ()).throw(AssertionError('unpaid FFT')))
    r=d.features(x,profile='cheap')
    assert r['cheap'].shape==(12,) and r['full'] is None and np.array_equal(x,saved)
    assert np.allclose(r['cheap'][:4],[127.5,np.std(n),0,255])

def test_exact_constant_zero_spectrum_and_axismajor_shape():
    x=np.full((256,3),3.,np.float64);r=d.features(x)
    assert r['full'].shape==(24,) and np.array_equal(r['full'].reshape(3,8)[:,4:],np.zeros((3,4)))
    assert np.array_equal(r['cheap'].reshape(3,4),np.tile([3.,0.,3.,3.],(3,1)))

def test_mixed_binary_labels_equal_node_and_half_tie_one():
    y=np.tile([0,1],3).astype(np.int64);p=np.full(6,.5);nodes=np.repeat(np.arange(3),2)
    r=d.binary_score(y,p,nodes)
    assert r['NLL_nats']==pytest.approx(np.log(2)) and r['macroF1']==pytest.approx(1/3)
    assert np.array_equal(r['confusion_equal_node'],[[0.,.5],[0.,.5]])

def test_confusion_weights_windows_within_node_not_classes():
    y=np.tile([0,0,0,1],3).astype(np.int64);p=np.full(12,.5);nodes=np.repeat(np.arange(3),4)
    r=d.binary_score(y,p,nodes)
    assert np.array_equal(r['confusion_equal_node'],[[0.,.75],[0.,.25]])
    assert r['macroF1']==pytest.approx(.2)

def test_absent_class_has_zero_F1_without_rejecting_episode():
    r=d.binary_score(np.zeros(6,np.int64),np.zeros(6),np.repeat(np.arange(3),2))
    assert r['macroF1']==.5 and r['NLL_nats']==0

@pytest.mark.parametrize('bad',[np.nan,np.inf,-.01,1.01])
def test_invalid_probabilities_rejected(bad):
    with pytest.raises(ValueError):d.binary_score(np.zeros(3,np.int64),np.array([bad,.5,.5]),np.arange(3))

@pytest.mark.parametrize('subject,run',[(1,1),(1,2),(2,1),(2,2),(3,1),(3,2),(3,3),(4,1),(5,1),(5,2),(6,1),(6,2)])
def test_independent_window_roster_and_fields(subject,run):
    x=rows(600);x[300:320,10]=0
    assert replay.index_reference(x,subject,run)==d.window_index(x,subject,run)

def test_independent_feature_and_complete_cost_contract():
    n=np.arange(256,dtype=np.float64);x=np.column_stack((np.sin(n/7),np.cos(n/13),n%11))
    for profile in ('cheap','full'):
        primary=d.features(x,profile=profile);proof=replay.feature_reference(x,profile)
        assert np.allclose(primary[profile],proof['features'],rtol=1e-10,atol=1e-10)
        assert primary['costs']==replay.cost_reference(profile,proof['power'])
    assert np.allclose(primary['aux']['powers'],proof['power'].T,rtol=1e-10,atol=1e-10)

def test_independent_mixed_label_metrics_all_fields():
    y=np.tile([0,0,0,1],3).astype(np.int64);p=np.tile([.2,.5,.7,.9],3);nodes=np.repeat(np.arange(3),4)
    assert d.binary_score(y,p,nodes)==replay.metrics_reference(y,p,nodes)

def test_all_mandatory_bindings_checked_before_any_file_read(tmp_path,monkeypatch):
    known=tmp_path/'known';unknown=tmp_path/'untrusted';known.write_bytes(b'known')
    seen=[];monkeypatch.setattr(producer,'verify_file_evidence',lambda r:seen.append(r))
    for records in [[],[{'path':str(unknown)}],[{'path':str(known)},{'path':str(known)}]]:
        with pytest.raises(ValueError):producer.binding_set(records,[known])
    assert seen==[]

def test_all_preparations_authenticated_before_first_array_decode(monkeypatch):
    seen=[]
    def prep(s,r,cfg):
        if (s,r)==(6,2):raise ValueError('missing last mandatory preparation')
        return {}
    monkeypatch.setattr(producer,'config',lambda:{})
    monkeypatch.setattr(producer,'prepared',prep)
    monkeypatch.setattr(producer,'loadnpz',lambda p:seen.append(p))
    with pytest.raises(ValueError,match='missing last'):producer.load_inputs('cheap')
    assert seen==[]

@pytest.mark.parametrize('field',['command','returncode','header','kernel'])
def test_independent_C_provenance_rejects_one_field_mutation(tmp_path,field):
    qw=np.zeros((12,2),np.int8);qb=np.asarray([1,-1],np.int32);kernel=b'frozen C source'
    (tmp_path/'model.h').write_text(verifier.header_reference(qw,qb))
    (tmp_path/'kernel.c').write_bytes(kernel)
    compile_command=['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(tmp_path),str(tmp_path/'kernel.c'),'-o',str(tmp_path/'int8_head')]
    execute_command=[str(tmp_path/'int8_head'),str(tmp_path/'qx.bin'),str(tmp_path/'cacc.bin')]
    for name,cmd in [('compile',compile_command),('execute',execute_command)]:
        (tmp_path/(name+'.json')).write_text(json.dumps(dict(command=cmd,returncode=0,stdout='',stderr='',elapsed_seconds=.01)))
    verifier.check_C_evidence(tmp_path,qw,qb,kernel)
    if field in ('header','kernel'):
        q=tmp_path/('model.h' if field=='header' else 'kernel.c');q.write_bytes(q.read_bytes()+b'forged')
    else:
        q=tmp_path/'compile.json';r=json.loads(q.read_text());r[field]=['other-compiler'] if field=='command' else 1;q.write_text(json.dumps(r))
    with pytest.raises(ValueError):verifier.check_C_evidence(tmp_path,qw,qb,kernel)

def test_probability_costs_include_conversion_scales_and_softmax_max():
    costs=producer.fit_costs([], 'cheap',12,dict(W=np.zeros((12,2),np.int8),bias=np.zeros(2,np.int32)),{'cost':{'storage_bytes_float64':400}},3,1,2)
    assert costs['probability_per_job']['int32_to_float64_casts']==2
    assert costs['probability_per_job']['logit_scale_multiplications']==4
    assert costs['probability_per_job']['float_max_comparisons']==1

@pytest.mark.parametrize('dimension',[12,24])
def test_fresh_binary_C_kernel_matches_integer_math(tmp_path,dimension):
    qw=((np.arange(dimension*2).reshape(dimension,2)*17)%255-127).astype(np.int8)
    qb=np.asarray([3101,-724],np.int32)
    qx=((np.arange(5*dimension).reshape(5,dimension)*29)%255-127).astype(np.int8)
    acc=qx.astype(np.int64)@qw.astype(np.int64)+qb
    kernel=(Path(__file__).resolve().parents[1]/'src/autorole/models/int8_head.c').read_bytes()
    verifier.fresh_C(tmp_path,qw,qb,qx,kernel,acc)
    verifier.check_C_evidence(tmp_path,qw,qb,kernel)

def test_fractional_source_fields_cannot_be_truncated_to_integer():
    x=rows(256);b=io.BytesIO();np.savetxt(b,x,fmt='%d');raw=b.getvalue().replace(b'0 0 0 0 0 0 0 0 0 0 1',b'0 0.5 0 0 0 0 0 0 0 0 1',1)
    with pytest.raises(ValueError):d.parse_member(raw)

def test_source_clock_cannot_wrap_int64():
    x=rows(256);x[:,0]=np.arange(256,dtype=np.int64)*16+np.iinfo(np.int64).max-100
    with pytest.raises(ValueError):d.window_index(x,1,1)

def test_sourcefree_complete_preparation_fit_and_independent_replay(tmp_path,monkeypatch):
    """Two ordinary synthetic fits exercise both head widths and all file interfaces."""
    archive=tmp_path/'constructed.zip';root=tmp_path/'pipeline';root.mkdir()
    with zipfile.ZipFile(archive,'w') as z:
        for subject,run in producer.records():
            a=rows(600);t=np.arange(600)
            for axis in range(1,10):a[:,axis]=np.rint(1000*np.sin(t*(subject+1)/(8+axis))).astype(np.int64)
            a[:,10]=1+(t//256+subject)%2
            b=io.BytesIO();np.savetxt(b,a,fmt='%d');z.writestr(d.member(subject,run),b.getvalue())
    cfg=copy.deepcopy(yaml.safe_load(producer.CONFIG.read_bytes()))
    cfg['source'].update(archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=producer.sha(archive))
    @contextmanager
    def synthetic_archive(path):
        assert Path(path)==archive
        with zipfile.ZipFile(path) as z:yield z
    monkeypatch.setattr(producer,'BASE',root);monkeypatch.setattr(verifier,'BASE',root)
    monkeypatch.setattr(producer,'config',lambda:cfg);monkeypatch.setattr(producer,'verified_archive',synthetic_archive)
    def report(folder,result,stage,proof=False):
        result.update(complete=True,stage=stage,config=producer.ev(producer.CONFIG))
        if proof:result['all_required_proofs_complete']=True
        result['artifacts']=[producer.ev(q) for q in sorted(folder.iterdir()) if q.is_file()]
        (folder/'result.json').write_text(json.dumps(producer.plain(result)))
    for subject,run in producer.records():
        folder=producer.prepdir(subject,run);folder.mkdir(parents=True)
        report(folder,producer.prepare(cfg,subject,run,folder),'prepare')
        proof=root/f'proof_prepare/S{subject:02d}R{run:02d}';proof.mkdir(parents=True)
        report(proof,verifier.prepare(subject,run),'prepare',True)
    for profile in ('cheap','full'):
        folder=root/f'fits/p1_{profile}';folder.mkdir(parents=True)
        result=producer.fit(cfg,1,profile,folder);assert result['C_accumulator_parity']
        report(folder,result,'fit')
        proof=root/f'proof_fit/p1_{profile}';proof.mkdir(parents=True)
        result=verifier.fit(1,profile,proof)
        assert result['fresh_independent_C_build_execute_and_accumulators_exact'] and result['optimizer_refits']==0
        report(proof,result,'fit',True)
