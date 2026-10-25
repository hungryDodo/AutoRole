"""Materialize a bounded R1 continuous causal trace; not a policy or efficacy run."""
import argparse
import hashlib
import io
import json
import os
import resource
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/data'))
import run_locata_activity_pilot as pilot
import analyze_locata_fusion as fusion
from autorole.data import locata_activity_features as front
from autorole.data import locata_audio_source as source

SCHEMA = 'autorole.locata_continuous_trace.v1'; COUNT = 64; TOTAL = 2975; FIRST = 12000; STRIDE = 960
SPARSE_DENSE = (0, 11, 23, 34, 46, 58)


def endpoints(start=0, count=COUNT):
    if not 0 <= start < TOTAL or not 1 <= count <= COUNT or start + count > TOTAL: raise ValueError('invalid chunk cohort')
    return FIRST + STRIDE * np.arange(start, start + count, dtype=np.int64)


def readiness(cuts, wake_after):
    wake = np.asarray(wake_after, dtype=np.int64)
    if wake.shape != (len(cuts), 15): raise ValueError('wake shape')
    return (cuts[:, None] - wake >= front.HISTORY)


def accounting(cuts, start=0):
    starts = cuts - front.HISTORY + 1; unique = np.full(len(cuts), STRIDE, np.int32); charged = np.full(len(cuts), STRIDE, np.int32)
    if start == 0: unique[0] = front.HISTORY; charged[0] = FIRST
    return {'history_unique_samples_per_node': unique, 'continuous_charged_samples_per_node': charged,
            'frontend_calls': np.full(len(cuts), 15, np.int16), 'energy_classifier_calls': np.full(len(cuts), 15, np.int16),
            'mlp_classifier_calls': np.full(len(cuts), 15, np.int16), 'energy_payload_bytes': np.full(len(cuts), 180, np.int16),
            'mlp_payload_bytes': np.full(len(cuts), 180, np.int16), 'history_starts': starts}


def model_posterior(features, models):
    return {name: fusion.posterior(features, model, name) for name, model in models.items()}


def build_trace(reader, labels, models, sparse, on_decode=None, start=0, count=COUNT):
    cuts = endpoints(start, count); histories = []; features = np.empty((count, 15, 724), np.float32); windows = []
    for row, cut in enumerate(cuts):
        history = reader.history(int(cut), range(15))
        if on_decode is not None:
            on_decode()
        histories.append(history)
        windows.append(hashlib.sha256(np.ascontiguousarray(history.astype('<f8', copy=False)).tobytes()).hexdigest())
        for channel in range(15): features[row, channel] = front.activity_features(history[:, channel])
    target = (labels[0][cuts] + labels[1][cuts]).astype(np.uint8)
    if np.any(target > 2): raise ValueError('invalid activity labels')
    posteriors = model_posterior(features, models); predictions = {name: p.argmax(axis=-1).astype(np.uint8) for name, p in posteriors.items()}
    starts = cuts - front.HISTORY + 1
    if not np.all(starts[1:] - starts[:-1] == STRIDE): raise ValueError('endpoint stride')
    if any(not np.array_equal(histories[i][STRIDE:], histories[i+1][:-STRIDE]) for i in range(count-1)): raise ValueError('adjacent history overlap')
    sparse_rows = []
    for dense, cut in enumerate(cuts):
        matches = np.flatnonzero(sparse['cuts'] == cut)
        if len(matches) == 0: continue
        if len(matches) != 1: raise ValueError('duplicate sparse parity cut')
        old = int(matches[0]); detail = {'dense_index': start + dense, 'sparse_index': old, 'cut': int(cuts[dense]),
                  'feature_exact': bool(np.array_equal(features[dense], sparse['features'][old])),
                  'label_exact': bool(target[dense] == sparse['labels'][old])}
        if not detail['feature_exact'] or not detail['label_exact']: raise ValueError('sparse feature or label parity')
        for name, model in models.items():
            expected = fusion.posterior(sparse['features'][old:old+1], model, name)[0]
            if not np.allclose(posteriors[name][dense], expected, atol=1e-7, rtol=0) or not np.array_equal(predictions[name][dense], expected.argmax(axis=-1)):
                raise ValueError('sparse posterior parity')
        sparse_rows.append(detail)
    costs = accounting(cuts, start); reference_wake = np.zeros((count, 15), np.int64)
    commit = cuts - STRIDE; cold_wake = np.broadcast_to(commit[:, None], (count, 15)).copy()
    arrays = {'cuts': cuts, 'history_starts': costs.pop('history_starts'), 'commit_samples': commit,
              'labels': target, 'features': features, 'reference_ready_mask': readiness(cuts, reference_wake),
              'cold_after_commit_ready_mask': readiness(cuts, cold_wake), **costs,
              'energy_posterior': posteriors['energy'], 'mlp_posterior': posteriors['mlp'],
              'energy_predictions': predictions['energy'], 'mlp_predictions': predictions['mlp']}
    meta = {'window_sha256_little_endian_interleaved': windows, 'sparse_intersections': sparse_rows,
            'accounting': {'history_union_samples_per_node': int(costs['history_unique_samples_per_node'].sum()),
                           'continuous_charged_samples_per_node': int(costs['continuous_charged_samples_per_node'].sum()),
                           'history_union_sample_values_all15': int(costs['history_unique_samples_per_node'].sum()*15),
                           'continuous_charged_sample_values_all15': int(costs['continuous_charged_samples_per_node'].sum()*15),
                           'sample0_consumed': False, 'warmup_only_prefix_samples': 2400 if start == 0 else 0, 'per_cut_arrays_are_increments': True,
                           'energy_classifier_macs_per_call': 12, 'mlp_classifier_macs_per_call': 23264, 'payload_assumption': '12 bytes/node/cut/arm, payload only'},
            'timing': {'observation_available_after_inclusive_cut': True, 'compute_transport_delay_measured': False,
                       'reference_wake_after_sample': 0, 'cold_wake_after_sample': 'per-step commit_samples'}}
    return arrays, meta


def _module_hashes():
    modules = {'pilot': pilot, 'frontend': front, 'qualifier': pilot.qualifier,
               'fusion': fusion}
    return {'runner': pilot.sha(Path(__file__).read_bytes()),
            **{name: pilot.sha(Path(module.__file__).read_bytes())
               for name, module in modules.items()}}


def _semantic_bindings():
    clock = ROOT / 'outputs/p1r_spatial/locata_sample_clock_v1/clock_reference_audit_v1.json'
    clock_sha = 'f0547b7d66688cbf4d7ff72b1abbd33cd06da1acd11ba68a083ba281bec72aa8'
    report = json.loads(pilot._read_pinned(clock, clock_sha, 4 * 1024 * 1024))
    if not report.get('complete'):
        raise ValueError('clock audit incomplete')
    return {
        'vad_mapping': 'two pinned R1 VADs summed at inclusive cut',
        'activity_path': str(pilot.qualifier.ACTIVITY),
        'activity_sha256': pilot.qualifier.ACTIVITY_SHA,
        'directory_path': str(pilot.qualifier.DIRECTORY),
        'directory_sha256': pilot.qualifier.DIRECTORY_SHA,
        'clock_audit_path': str(clock), 'clock_audit_sha256': clock_sha,
        'clock': {'rate_hz': 48000, 'stride_samples': STRIDE, 'first_cut': FIRST},
    }


def _frozen_model(path, sha, method):
    model, binding = pilot.load_frozen_model(path, sha, method)
    report = json.loads(pilot._read_pinned(path, sha, 256 * 1024))
    binding['npz_artifact'] = report['npz_artifact']
    return model, binding


def _previous_trace(args, semantics, models):
    previous = json.loads(pilot._read_pinned(args.previous_report, args.previous_sha256, 256 * 1024))
    cohort = previous.get('cohort', {'start_index': 0, 'count': COUNT, 'total': TOTAL})
    if (previous.get('schema') != SCHEMA or not previous.get('complete')
            or previous.get('model_training') is not False
            or previous.get('recording2_opened') is not False or previous.get('recording3_opened') is not False
            or previous.get('source_pcm_opened') is not True
            or previous.get('provenance_before') != previous.get('provenance_after')
            or cohort.get('total') != TOTAL or cohort['start_index'] + cohort['count'] != args.start_index
            or previous.get('wave_sha256') != 'c6524f99af3d3a17244e3eb15d975d88ca8cc2a7dc9405e6a82a93e1beead167'
            or previous.get('semantic_bindings') != semantics or previous.get('model_bindings') != models
            or previous.get('input', {}).get('report_sha256') != pilot.PREPARE_SHA):
        raise ValueError('predecessor identity or continuity mismatch')
    for name, current in _module_hashes().items():
        expected = previous.get(name + '_sha256_before')
        if expected != previous.get(name + '_sha256_after'):
            raise ValueError('predecessor instrument changed')
        if name != 'runner' and expected != current:
            raise ValueError('predecessor dependency changed')
        if name == 'runner' and expected != current:
            commit = previous['provenance_before'].get('head', '')
            if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
                raise ValueError('invalid predecessor source commit')
            subprocess.run(['git', 'merge-base', '--is-ancestor', commit, 'HEAD'], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=5)
            blob = subprocess.check_output(['git', 'show', f'{commit}:scripts/data/prepare_locata_continuous_trace.py'],
                                           cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5)
            if pilot.sha(blob) != expected:
                raise ValueError('predecessor historical runner mismatch')
    artifact = previous['npz_artifact']
    raw = pilot._read_pinned(artifact['path'], artifact['sha256'], 8 * 1024 * 1024)
    if len(raw) != artifact['size_bytes']:
        raise ValueError('predecessor NPZ size mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(info.file_size for info in archive.infolist()) > 8 * 1024 * 1024:
            raise ValueError('predecessor expanded NPZ cap')
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        if not np.array_equal(arrays['cuts'], endpoints(cohort['start_index'], cohort['count'])):
            raise ValueError('predecessor cuts mismatch')
    return previous


def _previous_boundary(reader, previous, cut, on_decode):
    old_cut = cut - STRIDE
    old = reader.history(int(old_cut), range(15)); on_decode()
    new = reader.history(int(cut), range(15)); on_decode()
    digest = hashlib.sha256(np.ascontiguousarray(old.astype('<f8', copy=False)).tobytes()).hexdigest()
    if digest != previous['trace']['window_sha256_little_endian_interleaved'][-1]:
        raise ValueError('predecessor last window mismatch')
    if not np.array_equal(old[STRIDE:], new[:-STRIDE]):
        raise ValueError('predecessor boundary overlap mismatch')
    return {'previous_cut': int(old_cut), 'current_cut': int(cut),
            'overlap_samples_per_channel': front.HISTORY - STRIDE, 'exact': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true'); parser.add_argument('--start-index', type=int, default=0); parser.add_argument('--count', type=int, default=COUNT); parser.add_argument('--previous-report'); parser.add_argument('--previous-sha256')
    required = ('wave', 'verification-report', 'verification-sha256',
                'prepare-report', 'prepare-report-sha256', 'energy-report',
                'energy-report-sha256', 'mlp-report', 'mlp-report-sha256',
                'output-json', 'output-npz')
    for name in required:
        parser.add_argument('--' + name)
    command = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(command)
    if not args.actual:
        print(json.dumps({'mode': 'dry_run', 'source_pcm_opened': False,
                          'writes_output': False, 'cuts': COUNT}))
        return 0
    if not 0 <= args.start_index < TOTAL or not 1 <= args.count <= COUNT or args.start_index + args.count > TOTAL: parser.error('invalid bounded cohort')
    if args.start_index == 0 and (args.previous_report or args.previous_sha256): parser.error('start zero forbids predecessor')
    if args.start_index > 0 and not (args.previous_report and args.previous_sha256): parser.error('continuation requires predecessor')
    if not all(getattr(args, name.replace('-', '_')) for name in required):
        parser.error('actual requires all pins and outputs')
    if (args.verification_sha256 != 'be5edfc1229478cd169a283e3a37111d706269b4fd82b8edbd5fa317da6082ee'
            or args.prepare_report_sha256 != pilot.PREPARE_SHA
            or args.energy_report_sha256 != pilot.FROZEN_MODEL_SHA['energy']
            or args.mlp_report_sha256 != pilot.FROZEN_MODEL_SHA['mlp']):
        parser.error('actual requires the frozen R1 source, prepare and model pins')
    paths = [Path(pilot.qualifier._output_path(value))
             for value in (args.output_json, args.output_npz)]
    if paths[0] == paths[1]:
        raise ValueError('duplicate output paths')
    fd = fusion.exclusive(paths[0])
    started = time.monotonic()
    result = {
        'schema': SCHEMA, 'complete': False, 'argv': command,
        'source_pcm_opened': False, 'pcm_samples_decoded': False,
        'recording2_opened': False, 'recording3_opened': False,
        'model_training': False,
        'scope': 'R1-only privileged all15 reference trace; not policy or efficacy evidence',
    }
    try:
        result['resource_gate'] = source._resources(paths[0].parent, 8 * 1024 * 1024)
        before, hashes = pilot.provenance(), _module_hashes()
        result.update(provenance_before=before,
                      **{key + '_sha256_before': value for key, value in hashes.items()})
        sparse, binding = fusion.load_features(args.prepare_report, args.prepare_report_sha256, 1)
        energy, energy_binding = _frozen_model(args.energy_report, args.energy_report_sha256, 'energy')
        mlp, mlp_binding = _frozen_model(args.mlp_report, args.mlp_report_sha256, 'mlp')
        if not np.array_equal(energy['mean'], mlp['mean']) or not np.array_equal(energy['std'], mlp['std']):
            raise ValueError('frozen normalizers differ')
        semantics = _semantic_bindings()
        previous = _previous_trace(args, semantics, {'energy': energy_binding, 'mlp': mlp_binding}) if args.start_index else None
        labels = pilot.qualifier.load_labels()
        result.update(input=binding, model_bindings={'energy': energy_binding, 'mlp': mlp_binding},
                      semantic_bindings=semantics)

        def mark_decoded():
            result['pcm_samples_decoded'] = True

        with front.VerifiedLocataWave(args.wave, args.verification_report,
                                     expected_verification_sha256=args.verification_sha256) as reader:
            result['source_pcm_opened'] = True
            if reader.wave_sha256 != 'c6524f99af3d3a17244e3eb15d975d88ca8cc2a7dc9405e6a82a93e1beead167':
                raise ValueError('frozen R1 WAV identity mismatch')
            result['wave_sha256'] = reader.wave_sha256
            result['source_verification'] = {
                'path': str(Path(args.verification_report).absolute()),
                'sha256': args.verification_sha256, 'wave_sha256': reader.wave_sha256,
                'wave_path': str(Path(args.wave).absolute()), 'wave_size_bytes': front.EXPANDED,
            }
            kwargs = {'on_decode': mark_decoded}
            boundary = _previous_boundary(reader, previous, int(endpoints(args.start_index, args.count)[0]), mark_decoded) if previous else None
            if args.start_index or args.count != COUNT: kwargs.update(start=args.start_index, count=args.count)
            arrays, meta = build_trace(reader, labels, {'energy': energy, 'mlp': mlp}, sparse, **kwargs)
            meta['previous_boundary'] = boundary
        with os.fdopen(fusion.exclusive(paths[1]), 'wb') as stream:
            np.savez_compressed(stream, **arrays)
        result.update(cohort={'start_index':args.start_index,'count':args.count,'total':TOTAL}, previous_binding=None if previous is None else {'report':str(Path(args.previous_report).absolute()),'sha256':args.previous_sha256,'npz_artifact':previous.get('npz_artifact')}, trace=meta, npz_artifact={
            'path': str(paths[1]), 'sha256': pilot.sha(paths[1].read_bytes()),
            'size_bytes': paths[1].stat().st_size,
        })
        after, hashes_after = pilot.provenance(), _module_hashes()
        result.update(provenance_after=after,
                      **{key + '_sha256_after': value for key, value in hashes_after.items()})
        if before != after or hashes != hashes_after:
            raise ValueError('provenance changed')
        result['complete'] = True
    except Exception as exc:
        result['terminal_error'] = f'{type(exc).__name__}: {exc}'
    result.update(elapsed_seconds=time.monotonic() - started,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    if result['complete'] and len(encoded) + paths[1].stat().st_size > 8 * 1024 * 1024:
        result.update(complete=False, terminal_error='output size cap exceeded')
        encoded = (json.dumps(result, sort_keys=True, allow_nan=False) + '\n').encode()
    with os.fdopen(fd, 'wb') as stream:
        stream.write(encoded)
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
