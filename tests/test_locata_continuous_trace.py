import importlib.util, json
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('continuous_trace',ROOT/'scripts/data/prepare_locata_continuous_trace.py')
runner=importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)

def test_endpoints_readiness_and_accounting():
    cuts=runner.endpoints(); assert cuts.tolist()[:2]==[12000,12960] and cuts[-1]==72480
    costs=runner.accounting(cuts); assert costs['history_starts'][0]==2401 and costs['history_unique_samples_per_node'].sum()==70080
    assert costs['continuous_charged_samples_per_node'].sum()==72480
    assert runner.readiness(cuts,np.zeros((64,15),np.int64)).all()
    assert not runner.readiness(cuts,np.broadcast_to((cuts-960)[:,None],(64,15))).any()
    w=100; assert not runner.readiness(np.array([w+9599]),np.full((1,15),w)).any()
    assert runner.readiness(np.array([w+9600]),np.full((1,15),w)).all()

def test_build_trace_overlap_and_sparse_parity(monkeypatch):
    class Reader:
        def history(self,cut,channels): return np.broadcast_to(np.arange(cut-9599,cut+1,dtype=np.float64)[:,None],(9600,15)).copy()
    monkeypatch.setattr(runner.front,'activity_features',lambda x:np.full(724,x[-1],np.float32))
    monkeypatch.setattr(runner.fusion,'posterior',lambda x,m,n:np.broadcast_to(np.array([.8,.1,.1],np.float32),(len(x),15,3)).copy())
    cuts=runner.endpoints(); labels=[np.zeros(80000,np.uint8),np.zeros(80000,np.uint8)]
    sparse={'cuts':cuts[list(runner.SPARSE_DENSE)],'features':np.stack([np.full((15,724),c,np.float32) for c in cuts[list(runner.SPARSE_DENSE)]]),'labels':np.zeros(6,np.uint8)}
    arrays,meta=runner.build_trace(Reader(),labels,{'energy':{},'mlp':{}},sparse)
    assert arrays['features'].shape==(64,15,724) and len(meta['sparse_intersections'])==6

def test_dry_run_has_no_io(monkeypatch,capsys):
    monkeypatch.setattr(runner.front,'VerifiedLocataWave',lambda *a,**k: pytest.fail('opened wave'))
    assert runner.main([])==0
    assert json.loads(capsys.readouterr().out)['source_pcm_opened'] is False


@pytest.mark.parametrize('failure', ['overlap', 'sparse'])
def test_broken_continuity_or_sparse_parity_fails(monkeypatch, failure):
    class Reader:
        def history(self, cut, channels):
            value = np.broadcast_to(np.arange(cut-9599, cut+1, dtype=np.float64)[:, None], (9600, 15)).copy()
            if failure == 'overlap' and cut == 12960:
                value[0, 0] += 1
            return value
    monkeypatch.setattr(runner.front, 'activity_features', lambda x: np.full(724, x[-1], np.float32))
    monkeypatch.setattr(runner.fusion, 'posterior', lambda x, m, n: np.broadcast_to(np.array([.8, .1, .1], np.float32), (len(x), 15, 3)).copy())
    cuts = runner.endpoints(); selected = cuts[list(runner.SPARSE_DENSE)]
    sparse = {'cuts': selected, 'features': np.stack([np.full((15, 724), c, np.float32) for c in selected]), 'labels': np.zeros(6, np.uint8)}
    if failure == 'sparse':
        sparse['features'][0, 0, 0] += 1
    with pytest.raises(ValueError, match='overlap|sparse feature'):
        runner.build_trace(Reader(), [np.zeros(80000, np.uint8)] * 2, {'energy': {}, 'mlp': {}}, sparse)


def actual_arguments(tmp_path):
    return ['--actual', '--wave', str(tmp_path/'wave'), '--verification-report', 'verify',
            '--verification-sha256', 'be5edfc1229478cd169a283e3a37111d706269b4fd82b8edbd5fa317da6082ee',
            '--prepare-report', 'prepare', '--prepare-report-sha256', runner.pilot.PREPARE_SHA,
            '--energy-report', 'energy', '--energy-report-sha256', runner.pilot.FROZEN_MODEL_SHA['energy'],
            '--mlp-report', 'mlp', '--mlp-report-sha256', runner.pilot.FROZEN_MODEL_SHA['mlp'],
            '--output-json', str(tmp_path/'trace.json'), '--output-npz', str(tmp_path/'trace.npz')]


@pytest.mark.parametrize('failure', [None, 'resource', 'provenance', 'decode'])
def test_actual_output_guards_and_truthful_source_flags(tmp_path, monkeypatch, failure):
    def resources(*args):
        if failure == 'resource':
            raise ValueError('memory resource gate failed')
        return {'accepted': True}
    class Reader:
        wave_sha256 = 'c6524f99af3d3a17244e3eb15d975d88ca8cc2a7dc9405e6a82a93e1beead167'
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    def build(*args, on_decode=None):
        on_decode()
        if failure == 'decode':
            raise ValueError('fixture failure after first decoded history')
        return {'cuts': runner.endpoints()}, {'fixture': True}
    versions = iter(({'head': 'before'}, {'head': 'after' if failure == 'provenance' else 'before'}))
    monkeypatch.setattr(runner.source, '_resources', resources)
    monkeypatch.setattr(runner.pilot, 'provenance', lambda: next(versions))
    monkeypatch.setattr(runner.front, 'VerifiedLocataWave', Reader)
    monkeypatch.setattr(runner.fusion, 'load_features', lambda *args: ({}, {}))
    monkeypatch.setattr(runner, '_frozen_model', lambda *args: ({'mean': np.zeros(724), 'std': np.ones(724)}, {}))
    monkeypatch.setattr(runner, '_semantic_bindings', lambda: {})
    monkeypatch.setattr(runner.pilot.qualifier, 'load_labels', lambda: [])
    monkeypatch.setattr(runner, 'build_trace', build)
    expected = 0 if failure is None else 1
    assert runner.main(actual_arguments(tmp_path)) == expected
    result = json.loads((tmp_path/'trace.json').read_text())
    assert result['complete'] == (failure is None)
    assert result['source_pcm_opened'] == (failure != 'resource')
    assert result['pcm_samples_decoded'] == (failure != 'resource')
    assert not result['model_training'] and not result['recording2_opened'] and not result['recording3_opened']
    if failure is None:
        with pytest.raises(ValueError, match='output parent'):
            runner.main(actual_arguments(tmp_path))


def test_unfrozen_input_identity_rejected_before_io(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.front, 'VerifiedLocataWave', lambda *args, **kwargs: pytest.fail('source opened'))
    args = actual_arguments(tmp_path); args[args.index('--verification-sha256')+1] = '0'*64
    with pytest.raises(SystemExit):
        runner.main(args)
    assert not (tmp_path/'trace.json').exists()


def test_final_chunk_sizes_and_continuation_accounting(monkeypatch):
    cuts = runner.endpoints(2944, 31)
    assert len(cuts) == 31 and cuts[-1] == 2867040
    cost = runner.accounting(cuts, 2944)
    assert all(value.shape == (31,) for value in cost.values())
    assert np.all(cost['history_unique_samples_per_node'] == 960)
    assert np.all(cost['continuous_charged_samples_per_node'] == 960)
    for start, count in ((-1, 1), (0, 65), (2974, 2), (2975, 1)):
        with pytest.raises(ValueError, match='cohort'):
            runner.endpoints(start, count)
    class Reader:
        def history(self, cut, channels):
            return np.broadcast_to(np.arange(cut-9599, cut+1, dtype=np.float64)[:, None], (9600, 15)).copy()
    monkeypatch.setattr(runner.front, 'activity_features', lambda x: np.full(724, x[-1], np.float32))
    monkeypatch.setattr(runner.fusion, 'posterior', lambda x, m, n: np.broadcast_to(np.array([.8, .1, .1], np.float32), (len(x), 15, 3)).copy())
    sparse = {'cuts': np.array([cuts[-1]]), 'features': np.full((1, 15, 724), cuts[-1], np.float32), 'labels': np.zeros(1, np.uint8)}
    arrays, meta = runner.build_trace(Reader(), [np.zeros(2867119, np.uint8)] * 2,
                                      {'energy': {}, 'mlp': {}}, sparse, start=2944, count=31)
    assert arrays['features'].shape == (31, 15, 724)
    assert arrays['cold_after_commit_ready_mask'].shape == (31, 15)
    assert meta['sparse_intersections'][0]['dense_index'] == 2974
    assert meta['accounting']['warmup_only_prefix_samples'] == 0


def test_predecessor_boundary_hash_and_overlap_guards():
    import hashlib
    class Reader:
        def history(self, cut, channels):
            return np.broadcast_to(np.arange(cut-9599, cut+1, dtype=np.float64)[:, None], (9600, 15)).copy()
    reader = Reader(); old = reader.history(72480, range(15))
    previous = {'trace': {'window_sha256_little_endian_interleaved': [hashlib.sha256(old.tobytes()).hexdigest()]}}
    assert runner._previous_boundary(reader, previous, 73440, lambda: None)['exact']
    previous['trace']['window_sha256_little_endian_interleaved'][-1] = '0'*64
    with pytest.raises(ValueError, match='last window'):
        runner._previous_boundary(reader, previous, 73440, lambda: None)


def test_predecessor_pins_and_identity_are_checked(tmp_path):
    import hashlib
    from types import SimpleNamespace
    npz = tmp_path/'previous.npz'; np.savez(npz, cuts=runner.endpoints())
    raw = npz.read_bytes(); hashes = runner._module_hashes()
    previous = {
        'schema': runner.SCHEMA, 'complete': True, 'model_training': False,
        'recording2_opened': False, 'recording3_opened': False, 'source_pcm_opened': True,
        'provenance_before': {'head': 'a'*40}, 'provenance_after': {'head': 'a'*40},
        'wave_sha256': 'c6524f99af3d3a17244e3eb15d975d88ca8cc2a7dc9405e6a82a93e1beead167',
        'semantic_bindings': {'fixture': True}, 'model_bindings': {'fixture': True},
        'input': {'report_sha256': runner.pilot.PREPARE_SHA},
        'npz_artifact': {'path': str(npz), 'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)},
        **{name+'_sha256_'+stage: sha for name, sha in hashes.items() for stage in ('before', 'after')},
    }
    path = tmp_path/'previous.json'
    def args():
        path.write_text(json.dumps(previous)); value = path.read_bytes()
        return SimpleNamespace(previous_report=str(path), previous_sha256=hashlib.sha256(value).hexdigest(), start_index=64)
    assert runner._previous_trace(args(), {'fixture': True}, {'fixture': True})['complete']
    previous['npz_artifact']['sha256'] = '0'*64
    with pytest.raises(ValueError):
        runner._previous_trace(args(), {'fixture': True}, {'fixture': True})
    previous['npz_artifact']['sha256'] = hashlib.sha256(raw).hexdigest()
    previous['recording2_opened'] = True
    with pytest.raises(ValueError, match='identity'):
        runner._previous_trace(args(), {'fixture': True}, {'fixture': True})
