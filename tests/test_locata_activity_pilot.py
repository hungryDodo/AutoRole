import hashlib
import importlib.util
import json
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("locata_pilot", ROOT / "scripts/data/run_locata_activity_pilot.py")
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_cohort_boundaries():
    ids, cuts = pilot.cohort()
    endpoints = np.arange(12000, pilot.front.FRAMES, 960)
    assert len(endpoints) == 2975 and len(ids) == len(np.unique(ids)) == 256
    assert (ids[0], ids[-1]) == (0, 2974)
    np.testing.assert_array_equal(cuts, endpoints[ids])


def _selection_model(tmp_path, method):
    shapes = [(4, 3), (3,)] if method == 'energy' else [(724, 32), (32,), (32, 3), (3,)]
    arrays = {'mean': np.zeros(724), 'std': np.ones(724), 'predictions': np.zeros((256, 15), dtype=np.uint8), 'loss_trace': np.ones(33)}
    arrays.update({f'parameter_{i}': np.zeros(shape) for i, shape in enumerate(shapes)})
    path = tmp_path / f'{method}.npz'; np.savez_compressed(path, **arrays); raw = path.read_bytes()
    report = {'schema': pilot.SCHEMA, 'stage': method, 'method': method, 'complete': True,
              'source_recording': pilot.RECORDING, 'shared_weights': True, 'shared_normalizer': True,
              'provenance_unchanged': True, 'epochs': 32, 'seed': 81731, 'prepare_report_sha256': pilot.PREPARE_SHA,
              'parameters': int(sum(np.prod(s) for s in shapes)), 'npz_artifact': {'path': str(path), 'sha256': pilot.sha(raw), 'size_bytes': len(raw)}}
    report_path = tmp_path / f'{method}.json'; report_path.write_text(json.dumps(report))
    return report_path, pilot.sha(report_path.read_bytes()), report


def test_selection_frozen_models_and_causal_cuts(tmp_path, monkeypatch):
    energy, energy_sha, _ = _selection_model(tmp_path, 'energy')
    mlp, mlp_sha, _ = _selection_model(tmp_path, 'mlp')
    monkeypatch.setattr(pilot, 'FROZEN_MODEL_SHA', {'energy': energy_sha, 'mlp': mlp_sha})
    wave = tmp_path / 'source.wav'; verification = tmp_path / 'verified.json'; qualpath = tmp_path / 'qualification.json'
    qualification = {'complete': True, 'source_recording': pilot.R2_RECORDING, 'pcm_samples_decoded': True,
                     'features_computed': True, 'model_training': False, 'frames': 3006464, 'channels': 15,
                     'model_evaluation': False, 'selection_audio_opened': True, 'selection_labels_accessed': True, 'recording3_opened': False,
                     'channel_min': [0.0]*15, 'channel_max': [0.0]*15, 'channel_rms': [0.0]*15,
                     'sample_rate_hz': 48000, 'verification_report_path': str(verification), 'verification_report_sha256': 'b'*64,
                     'wave_path': str(wave), 'wave_sha256': 'c'*64, 'activity_metadata_sha256': pilot.qualifier.R2_METADATA_QUALIFICATION_SHA}
    qualpath.write_text(json.dumps(qualification)); seen = []
    class FakeReader:
        wave_sha256 = 'c'*64
        def __init__(self, *args, **kwargs): assert kwargs['recording'] == 2
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def history(self, cut, channels):
            seen.append(cut); assert tuple(channels) == tuple(range(15)); return np.zeros((9600, 15))
    monkeypatch.setattr(pilot.front, 'VerifiedLocataWave', FakeReader)
    monkeypatch.setattr(pilot.front, 'activity_features', lambda history: np.zeros(724, dtype=np.float32))
    monkeypatch.setattr(pilot.qualifier, 'load_recording2_labels', lambda _: [np.zeros(3006464, dtype=np.uint8), np.ones(3006464, dtype=np.uint8)])
    monkeypatch.setattr(pilot, 'fit', lambda *a, **k: pytest.fail('selection must not fit'))
    arrays, details = pilot.selection(wave, verification, 'b'*64, qualpath, pilot.sha(qualpath.read_bytes()), 'unused', energy, energy_sha, mlp, mlp_sha)
    assert arrays['features'].shape == (256, 15, 724) and arrays['labels'].tolist() == [1]*256
    assert len(set(seen)) == 256 and seen == arrays['cuts'].tolist() and seen[0] == 12000 and seen[-1] < 3006464
    assert details['models']['energy']['pooled']['confusion'][1][0] == 3840
    assert len(details['models']['mlp']['chronological_blocks']) == 10 and details['controls']['train_prior']['class'] == 2
    with pytest.raises(ValueError, match='SHA'): pilot.load_frozen_model(energy, '0'*64, 'energy')
    qualification['wave_sha256'] = 'd'*64; qualpath.write_text(json.dumps(qualification))
    with pytest.raises(ValueError, match='WAV SHA'):
        pilot.selection(wave, verification, 'b'*64, qualpath, pilot.sha(qualpath.read_bytes()), 'unused', energy, energy_sha, mlp, mlp_sha)


def test_selection_cli_failure_and_exclusive_output(tmp_path, monkeypatch, capsys):
    assert pilot.main([]) == 0 and 'dry_run' in capsys.readouterr().out
    monkeypatch.setattr(pilot, 'selection', lambda *a: (_ for _ in ()).throw(ValueError('synthetic failure')))
    output = tmp_path / 'report.json'; npz = tmp_path / 'out.npz'
    args = ['--stage', 'selection', '--wave', 'wave', '--verification-report', 'verify', '--verification-sha256', 'a'*64,
            '--qualification-report', 'qual', '--qualification-sha256', 'b'*64, '--metadata-dir', 'metadata',
            '--energy-report', 'energy', '--energy-sha256', 'c'*64, '--mlp-report', 'mlp', '--mlp-sha256', 'd'*64,
            '--output-json', str(output), '--output-npz', str(npz)]
    assert pilot.main(args) == 1 and not npz.exists()
    saved = json.loads(output.read_text()); assert not saved['complete'] and not saved['model_training'] and 'synthetic failure' in saved['terminal_error']
    before = output.read_bytes(); assert pilot.main(args) == 1 and output.read_bytes() == before


@pytest.mark.parametrize("hidden", [False, True])
def test_gradients_against_finite_differences(hidden):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(7, 4))
    y = np.array([0, 1, 2, 0, 1, 0, 2])
    weights = len(y) / (3 * np.bincount(y))
    params = [rng.normal(size=(4, 3)), rng.normal(size=3)]
    if hidden:
        params = [rng.normal(size=(4, 5)), rng.normal(size=5), rng.normal(size=(5, 3)), rng.normal(size=3)]
    _, grads, _ = pilot.loss_gradient(x, y, weights, params)
    for parameter, gradient in zip(params, grads):
        for index in np.ndindex(parameter.shape):
            before = parameter[index]
            parameter[index] = before + 1e-6
            plus = pilot.loss_gradient(x, y, weights, params)[0]
            parameter[index] = before - 1e-6
            minus = pilot.loss_gradient(x, y, weights, params)[0]
            parameter[index] = before
            np.testing.assert_allclose(gradient[index], (plus - minus) / 2e-6, atol=2e-7, rtol=2e-5)


@pytest.mark.parametrize("method", ["energy", "mlp"])
def test_fit_deterministic_shared_normalizer_and_cost(method):
    rng = np.random.default_rng(4)
    labels = np.tile(np.arange(3, dtype=np.uint8), 8)
    features = rng.normal(0, 0.1, (24, 2, 724)).astype(np.float32)
    features[:, :, :3] += np.eye(3)[labels, None, :].astype(np.float32)
    arrays, report = pilot.fit(features, labels, method)
    again, repeat = pilot.fit(features, labels, method)
    assert report == repeat and report["loss_trace"][-1] < report["loss_trace"][0]
    assert len(report["loss_trace"]) == 33
    assert report["parameters"] == (15 if method == "energy" else 23299)
    assert report["classifier_macs"] == (12 if method == "energy" else 23264)
    np.testing.assert_array_equal(arrays["predictions"], again["predictions"])
    np.testing.assert_allclose(arrays["mean"], features.reshape(-1, 724).mean(axis=0), atol=1e-7)
    np.testing.assert_allclose(arrays["std"], features.reshape(-1, 724).std(axis=0), atol=1e-7)


def test_metrics_controls_and_failures():
    result = pilot.metrics(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1]))
    assert result["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    np.testing.assert_allclose(result["per_class_f1"], [2 / 3, 1 / 2, 0])
    x = np.zeros((3, 2, 724), dtype=np.float32)
    with pytest.raises(ValueError):
        pilot.fit(x, np.array([0, 0, 1]), "energy")
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        pilot.fit(x, np.array([0, 1, 2]), "energy")
    with pytest.raises(ValueError):
        pilot.fit(np.zeros((3, 2, 4)), np.array([0, 1, 2]), "energy")
    for labels in (np.array([0., 1.5, 2.]), np.array([0., np.nan, 2.]), np.array([0., 1., 2.])):
        with pytest.raises(ValueError):
            pilot.fit(np.zeros((3, 2, 724)), labels, "energy")
    for shape, labels in (((0, 2, 724), np.array([], dtype=int)), ((3, 0, 724), np.arange(3))):
        with pytest.raises(ValueError):
            pilot.fit(np.zeros(shape), labels, "energy")
    _, result = pilot.fit(np.zeros((3, 2, 724)), np.array([0, 1, 2]), "energy")
    assert result["controls"]["train_prior"]["class"] == 0
    assert result["controls"]["0"]["confusion"] == [[2, 0, 0], [2, 0, 0], [2, 0, 0]]


def test_prepared_integrity_and_shape(tmp_path):
    ids, cuts = pilot.cohort()
    path = tmp_path / "features.npz"
    np.savez_compressed(path, features=np.zeros((256, 15, 724), dtype=np.float32),
                        labels=np.arange(256, dtype=np.uint8) % 3, endpoint_indices=ids, cuts=cuts)
    raw = path.read_bytes()
    report = {"schema": pilot.SCHEMA, "stage": "prepare", "complete": True,
              "source_recording": pilot.RECORDING, "provenance": pilot.provenance(),
              "npz_artifact": {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}}
    report_path = tmp_path / "prepare.json"
    report_path.write_text(json.dumps(report))
    pin = hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert pilot.load_prepared(path, report_path, pin)["features"].shape == (256, 15, 724)
    original = report["provenance"]["pilot_sha256"]
    report["provenance"]["pilot_sha256"] = "0" * 64
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="identity"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())
    report["provenance"]["pilot_sha256"] = original
    report_path.write_text(json.dumps(report))
    pin = hashlib.sha256(report_path.read_bytes()).hexdigest()
    path.write_bytes(raw + b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        pilot.load_prepared(path, report_path, pin)
    report_path.write_text(report_path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        pilot.load_prepared(path, report_path, pin)
    np.savez_compressed(path, features=np.zeros((256, 14, 724), dtype=np.float32),
                        labels=np.arange(256, dtype=np.uint8) % 3, endpoint_indices=ids, cuts=cuts)
    raw = path.read_bytes()
    report["npz_artifact"].update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="prepared arrays"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())
    ids_float = ids.astype(float)
    np.savez_compressed(path, features=np.zeros((256, 15, 724), dtype=np.float32),
                        labels=np.arange(256, dtype=np.uint8) % 3, endpoint_indices=ids_float, cuts=cuts)
    raw = path.read_bytes()
    report["npz_artifact"].update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="prepared arrays"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index in range(4):
            archive.writestr(f"{index}.npy", b"0" * (4 * 1024 * 1024))
    raw = buffer.getvalue()
    path.write_bytes(raw)
    report["npz_artifact"].update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="expanded"):
        pilot.load_prepared(path, report_path, hashlib.sha256(report_path.read_bytes()).hexdigest())


def test_cli_dry_run_failure_and_existing_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pilot, "prepare", lambda *args: pytest.fail("dry run opened source"))
    assert pilot.main([]) == 0
    assert json.loads(capsys.readouterr().out)["source_opened"] is False
    report, npz = tmp_path / "result.json", tmp_path / "result.npz"
    args = ["--stage", "energy", "--prepared-npz", "missing.npz", "--prepare-report", "missing.json",
            "--prepare-report-sha256", "0" * 64, "--output-npz", str(npz), "--output-json", str(report)]
    assert pilot.main(args) == 1
    result = json.loads(report.read_text())
    assert not result["complete"] and result["terminal_error"] and not npz.exists()
    assert not result["model_training"] and not result["eval_data_opened"] and result["argv"]
    old = report.read_bytes()
    monkeypatch.setattr(pilot, "load_prepared", lambda *args: pytest.fail("existing output opened source"))
    assert pilot.main(args) == 1 and report.read_bytes() == old


def test_cli_prepare_then_fit_binds_artifacts(tmp_path, monkeypatch):
    ids, cuts = pilot.cohort()
    x = np.zeros((256, 15, 724), dtype=np.float32)
    y = np.arange(256, dtype=np.uint8) % 3
    x[:, :, :3] = np.eye(3, dtype=np.float32)[y, None, :]
    monkeypatch.setattr(pilot, "prepare", lambda *args: ({"features": x, "labels": y, "endpoint_indices": ids, "cuts": cuts}, {"wave_sha256": "0" * 64}))
    prep_npz, prep_json = tmp_path / "prep.npz", tmp_path / "prep.json"
    assert pilot.main(["--stage", "prepare", "--wave", "unused", "--verification-report", "unused",
                       "--verification-sha256", "0" * 64, "--output-npz", str(prep_npz), "--output-json", str(prep_json)]) == 0
    prep = json.loads(prep_json.read_text())
    assert prep["complete"] and not prep["model_training"] and not prep["eval_data_opened"]
    assert prep["provenance_unchanged"] and prep["provenance"] == prep["provenance_after"]
    fit_npz, fit_json = tmp_path / "fit.npz", tmp_path / "fit.json"
    assert pilot.main(["--stage", "energy", "--prepared-npz", str(prep_npz), "--prepare-report", str(prep_json),
                       "--prepare-report-sha256", hashlib.sha256(prep_json.read_bytes()).hexdigest(),
                       "--output-npz", str(fit_npz), "--output-json", str(fit_json)]) == 0
    result = json.loads(fit_json.read_text())
    assert result["complete"] and result["model_training"] and not result["eval_data_opened"]
    assert result["unique_time_cuts"] == 256 and result["channel_examples"] == 3840
    assert result["shared_weights"] and result["shared_normalizer"] and result["provenance_unchanged"]
    for report, artifact in ((prep, prep_npz), (result, fit_npz)):
        raw = artifact.read_bytes()
        assert report["npz_artifact"] == {"path": str(artifact), "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def test_cli_rejects_provenance_mutation(tmp_path, monkeypatch):
    snapshots = iter([{"head": "before"}, {"head": "after"}])
    monkeypatch.setattr(pilot.qualifier, "provenance", lambda: next(snapshots))
    monkeypatch.setattr(pilot, "prepare", lambda *args: ({"x": np.zeros(1)}, {}))
    report, npz = tmp_path / "report.json", tmp_path / "out.npz"
    assert pilot.main(["--stage", "prepare", "--wave", "unused", "--verification-report", "unused",
                       "--verification-sha256", "0" * 64, "--output-npz", str(npz), "--output-json", str(report)]) == 1
    result = json.loads(report.read_text())
    assert not result["complete"] and "provenance changed" in result["terminal_error"]
    assert not result["provenance_unchanged"] and not npz.exists()
