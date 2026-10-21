"""Bounded native count pilot: train fitting and frozen recording-two inference."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/data"))

import numpy as np

from autorole.data import locata_activity_features as front
import check_locata_activity as qualifier

SCHEMA = "autorole.locata_activity_pilot.v1"
RECORDING = "dev/task4/recording1/dicit"
PREPARE_SHA = 'ac14eca33ead8bda517c4af4da1ca9877f6430b7519ae6ee028cbcf5fd91a58f'
FROZEN_MODEL_SHA = {'energy': 'e507f76a9aa32ddf351a799878e0c8d08b7e24fbaee0bb1cca7f299afce1d07c',
                    'mlp': 'c1ed4fe877a737e7c187bd84fca883150279f54e91f3feab82d1692a7e5dbb02'}
R2_RECORDING = 'dev/task4/recording2/dicit'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def provenance():
    value = qualifier.provenance()
    value["pilot_sha256"] = sha(Path(__file__).read_bytes())
    value["qualifier_sha256"] = sha(Path(qualifier.__file__).read_bytes())
    return value


def cohort():
    endpoints = np.arange(12000, front.FRAMES, 960, dtype=np.int64)
    if len(endpoints) != 2975:
        raise ValueError("unexpected recording endpoint count")
    indices = np.linspace(0, len(endpoints) - 1, 256, dtype=np.int64)
    if len(np.unique(indices)) != 256:
        raise ValueError("cohort indices are not unique")
    return indices, endpoints[indices]


def prepare(wave, report, report_sha):
    ids, cuts = cohort()
    features = np.empty((256, 15, 724), dtype=np.float32)
    with front.VerifiedLocataWave(wave, report, expected_verification_sha256=report_sha) as reader:
        for i, cut in enumerate(cuts):
            history = reader.history(int(cut), range(15))
            for channel in range(15):
                features[i, channel] = front.activity_features(history[:, channel])
        wave_sha = reader.wave_sha256
    labels = qualifier.load_labels()
    target = (labels[0][cuts] + labels[1][cuts]).astype(np.uint8)
    if np.any(target > 2):
        raise ValueError("invalid activity target")
    return {"features": features, "labels": target, "endpoint_indices": ids, "cuts": cuts}, {
        "wave_path": str(Path(wave).absolute()), "wave_sha256": wave_sha,
        "verification_report_path": str(Path(report).absolute()), "verification_report_sha256": report_sha,
        "labels_evaluator_only": True, "features_shape": list(features.shape),
    }


def _read_pinned(path, expected, cap):
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("invalid pinned SHA-256")
    fd = front._open_regular(path)
    try:
        if os.fstat(fd).st_size > cap:
            raise ValueError("artifact exceeds size cap")
        chunks = []
        while chunk := os.read(fd, 65536):
            chunks.append(chunk)
            if sum(map(len, chunks)) > cap:
                raise ValueError("artifact exceeds size cap")
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if sha(raw) != expected:
        raise ValueError("artifact SHA-256 mismatch")
    return raw


def load_prepared(npz_path, report_path, report_sha):
    raw = _read_pinned(report_path, report_sha, 65536)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate report key")
            result[key] = value
        return result
    report = json.loads(raw, object_pairs_hook=unique)
    artifact = report.get("npz_artifact", {})
    current = provenance()
    if (report.get("schema") != SCHEMA or report.get("stage") != "prepare"
            or report.get("complete") is not True or report.get("source_recording") != RECORDING
            or artifact.get("path") != str(Path(npz_path).absolute())
            or any(report.get("provenance", {}).get(key) != current[key] for key in
                   ("task_config_sha256", "frontend_sha256", "pilot_sha256", "qualifier_sha256"))):
        raise ValueError("prepared report identity mismatch")
    data = _read_pinned(npz_path, artifact.get("sha256"), 16 * 1024 * 1024)
    if len(data) != artifact.get("size_bytes"):
        raise ValueError("prepared artifact size mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as zipped:
        members = zipped.infolist()
        if len(members) != 4 or sum(item.file_size for item in members) > 12 * 1024 * 1024:
            raise ValueError("prepared expanded artifact exceeds limit or member count")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if set(archive.files) != {"features", "labels", "endpoint_indices", "cuts"}:
            raise ValueError("unexpected prepared arrays")
        arrays = {name: archive[name] for name in archive.files}
    ids, cuts = cohort()
    x, y = arrays["features"], arrays["labels"]
    if (x.shape != (256, 15, 724) or x.dtype != np.float32 or not np.isfinite(x).all()
            or y.shape != (256,) or y.dtype != np.uint8 or np.any(y > 2)
            or arrays["endpoint_indices"].shape != (256,) or arrays["endpoint_indices"].dtype.kind not in "iu"
            or arrays["cuts"].shape != (256,) or arrays["cuts"].dtype.kind not in "iu"
            or not np.array_equal(arrays["endpoint_indices"], ids)
            or not np.array_equal(arrays["cuts"], cuts)):
        raise ValueError("invalid prepared arrays or cohort")
    return arrays


def loss_gradient(x, y, weights, params):
    """Balanced mean cross-entropy plus 1e-4/2 L2 on weights only."""
    if len(params) == 2:
        w, b = params
        logits = x @ w + b
    else:
        w, b, v, c = params
        hidden_pre = x @ w + b
        hidden = np.maximum(hidden_pre, 0)
        logits = hidden @ v + c
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -np.mean(weights[y] * log_probs[np.arange(len(y)), y])
    loss += 0.5e-4 * sum(np.sum(p * p) for p in params[::2])
    dlogits = np.exp(log_probs)
    dlogits[np.arange(len(y)), y] -= 1
    dlogits *= weights[y, None] / len(y)
    if len(params) == 2:
        grads = [x.T @ dlogits + 1e-4 * w, dlogits.sum(axis=0)]
    else:
        dh = (dlogits @ v.T) * (hidden_pre > 0)
        grads = [x.T @ dh + 1e-4 * w, dh.sum(axis=0), hidden.T @ dlogits + 1e-4 * v, dlogits.sum(axis=0)]
    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads):
        raise ValueError("nonfinite loss or gradient")
    return float(loss), grads, logits


def metrics(y, prediction):
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (y, prediction), 1)
    numerator = 2 * np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(numerator, denominator, out=np.zeros(3, dtype=float), where=denominator != 0)
    return {"accuracy": float(np.mean(y == prediction)), "macro_f1": float(f1.mean()),
            "per_class_f1": f1.tolist(), "confusion": confusion.tolist()}


def load_frozen_model(report_path, report_sha, method):
    if report_sha != FROZEN_MODEL_SHA.get(method): raise ValueError('frozen model report SHA mismatch')
    report = json.loads(_read_pinned(report_path, report_sha, 65536))
    artifact = report.get('npz_artifact', {})
    if (report.get('schema') != SCHEMA or report.get('stage') != method or report.get('method') != method
            or report.get('complete') is not True or report.get('source_recording') != RECORDING
            or report.get('shared_weights') is not True or report.get('shared_normalizer') is not True
            or report.get('provenance_unchanged') is not True or report.get('epochs') != 32
            or report.get('seed') != 81731 or report.get('prepare_report_sha256') != PREPARE_SHA):
        raise ValueError('frozen model report identity mismatch')
    raw = _read_pinned(artifact['path'], artifact['sha256'], 16 * 1024 * 1024)
    if len(raw) != artifact['size_bytes']: raise ValueError('frozen model size mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as zipped:
        if sum(item.file_size for item in zipped.infolist()) > 16 * 1024 * 1024: raise ValueError('frozen model expanded size limit')
    count = 2 if method == 'energy' else 4
    names = {'mean', 'std', 'predictions', 'loss_trace'} | {f'parameter_{i}' for i in range(count)}
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != len(names) or set(archive.files) != names: raise ValueError('unexpected frozen model arrays')
        arrays = {name: archive[name] for name in names}
    shapes = [(4, 3), (3,)] if method == 'energy' else [(724, 32), (32,), (32, 3), (3,)]
    if (arrays['mean'].shape != (724,) or arrays['std'].shape != (724,)
            or arrays['predictions'].shape != (256, 15) or arrays['predictions'].dtype != np.uint8
            or arrays['loss_trace'].shape != (33,) or np.any(arrays['predictions'] > 2)
            or any(arrays[f'parameter_{i}'].shape != shape for i, shape in enumerate(shapes))
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for k, a in arrays.items() if k != 'predictions')
            or np.any(arrays['std'] <= 0) or report.get('parameters') != sum(np.prod(s) for s in shapes)):
        raise ValueError('invalid frozen model arrays')
    return arrays, {'report_path': str(Path(report_path).absolute()), 'report_sha256': report_sha,
                    'npz_path': artifact['path'], 'npz_sha256': artifact['sha256']}


def selection(wave, verification_report, verification_sha, qualification_path, qualification_sha,
              metadata_dir, energy_report, energy_sha, mlp_report, mlp_sha):
    qualification = json.loads(_read_pinned(qualification_path, qualification_sha, 65536))
    if (qualification.get('complete') is not True or qualification.get('source_recording') != R2_RECORDING
            or qualification.get('pcm_samples_decoded') is not True or qualification.get('features_computed') is not True
            or qualification.get('model_training') is not False or qualification.get('model_evaluation') is not False
            or qualification.get('selection_audio_opened') is not True or qualification.get('selection_labels_accessed') is not True
            or qualification.get('recording3_opened') is not False or qualification.get('frames') != 3006464
            or qualification.get('channels') != 15 or qualification.get('sample_rate_hz') != 48000
            or qualification.get('verification_report_path') != str(Path(verification_report).absolute())
            or qualification.get('verification_report_sha256') != verification_sha
            or qualification.get('wave_path') != str(Path(wave).absolute())
            or qualification.get('activity_metadata_sha256') != qualifier.R2_METADATA_QUALIFICATION_SHA):
        raise ValueError('recording-two qualification identity mismatch')
    for key in ('channel_min', 'channel_max', 'channel_rms'):
        values = np.asarray(qualification.get(key), dtype=np.float64)
        if values.shape != (15,) or not np.isfinite(values).all(): raise ValueError('invalid qualified finite-scan summary')
    energy, energy_binding = load_frozen_model(energy_report, energy_sha, 'energy')
    mlp, mlp_binding = load_frozen_model(mlp_report, mlp_sha, 'mlp')
    if not np.array_equal(energy['mean'], mlp['mean']) or not np.array_equal(energy['std'], mlp['std']):
        raise ValueError('frozen normalizers differ')
    endpoints = np.arange(12000, 3006464, 960, dtype=np.int64)
    ids = np.linspace(0, len(endpoints)-1, 256, dtype=np.int64); cuts = endpoints[ids]
    if len(np.unique(ids)) != 256: raise ValueError('selection cohort is not unique')
    features = np.empty((256, 15, 724), dtype=np.float32)
    with front.VerifiedLocataWave(wave, verification_report, expected_verification_sha256=verification_sha, recording=2) as reader:
        if reader.wave_sha256 != qualification.get('wave_sha256'): raise ValueError('qualified WAV SHA mismatch')
        for i, cut in enumerate(cuts):
            history = reader.history(int(cut), range(15))
            for channel in range(15): features[i, channel] = front.activity_features(history[:, channel])
    x = (features.reshape(-1, 724).astype(np.float64) - energy['mean']) / energy['std']
    predictions = {}
    for method, model in [('energy', energy), ('mlp', mlp)]:
        logits = (x[:, :4] if method == 'energy' else x) @ model['parameter_0'] + model['parameter_1']
        if method == 'mlp': logits = np.maximum(logits, 0) @ model['parameter_2'] + model['parameter_3']
        if not np.isfinite(logits).all(): raise ValueError('nonfinite selection logits')
        predictions[method] = np.argmax(logits, axis=1).reshape(256, 15).astype(np.uint8)
    labels = qualifier.load_recording2_labels(metadata_dir)
    target = (labels[0][cuts] + labels[1][cuts]).astype(np.uint8)
    if np.any(target > 2): raise ValueError('invalid selection labels')
    y = np.broadcast_to(target[:, None], (256, 15)); blocks = np.array_split(np.arange(256), 10)
    def describe(pred):
        return {'pooled': metrics(y.ravel(), pred.ravel()), 'per_channel': [metrics(target, pred[:, c]) for c in range(15)],
                'chronological_blocks': [{'first_index': int(b[0]), 'last_index': int(b[-1]),
                                          **metrics(y[b].ravel(), pred[b].ravel())} for b in blocks]}
    controls = {str(k): describe(np.full((256, 15), k, dtype=np.uint8)) for k in range(3)}
    controls['train_prior'] = {'class': 2, **controls['2']}
    arrays = {'features': features, 'labels': target, 'endpoint_indices': ids, 'cuts': cuts,
              'energy_predictions': predictions['energy'], 'mlp_predictions': predictions['mlp']}
    return arrays, {'models': {k: describe(v) for k, v in predictions.items()}, 'controls': controls,
                    'class_counts_windows': np.bincount(target, minlength=3).tolist(), 'model_bindings': {'energy': energy_binding, 'mlp': mlp_binding},
                    'qualification_sha256': qualification_sha, 'verification_report_sha256': verification_sha,
                    'classifier_macs': {'energy': 12, 'mlp': 23264}, 'cost_excludes': 'frontend, normalization, softmax; not a board measurement',
                    'dependence': 'one recording, correlated channels and cuts; descriptive blocks are not independent replications'}


def fit(features, labels, method):
    if (features.ndim != 3 or features.shape[0] == 0 or features.shape[1] == 0 or features.shape[2] != 724
            or labels.shape != (len(features),) or labels.dtype.kind not in "iu"
            or not np.isfinite(features).all() or np.any(labels > 2) or np.any(labels < 0)):
        raise ValueError("invalid training arrays")
    if method not in ("energy", "mlp"):
        raise ValueError("unknown model")
    counts = np.bincount(labels.astype(np.int64), minlength=3)
    if len(counts) != 3 or np.any(counts == 0):
        raise ValueError("training cohort must contain all three classes")
    flat = features.reshape(-1, 724).astype(np.float64)
    mean = flat.mean(axis=0)
    std = np.maximum(flat.std(axis=0), 1e-6)
    dim = 4 if method == "energy" else 724
    x = ((flat - mean) / std)[:, :dim]
    y = np.repeat(labels.astype(np.int64), features.shape[1])
    class_weights = len(y) / (3 * np.bincount(y, minlength=3))
    rng = np.random.default_rng(81731)
    if method == "energy":
        params = [rng.normal(0, 0.01, (4, 3)), np.zeros(3)]
    else:
        params = [rng.normal(0, np.sqrt(2 / dim), (dim, 32)), np.zeros(32),
                  rng.normal(0, np.sqrt(2 / 32), (32, 3)), np.zeros(3)]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    trace = []
    for epoch in range(33):
        loss, grads, logits = loss_gradient(x, y, class_weights, params)
        trace.append(loss)
        if epoch == 32:
            break
        t = epoch + 1
        for i, (parameter, grad) in enumerate(zip(params, grads)):
            first[i] = 0.9 * first[i] + 0.1 * grad
            second[i] = 0.999 * second[i] + 0.001 * grad * grad
            parameter -= 0.003 * (first[i] / (1 - 0.9 ** t)) / (np.sqrt(second[i] / (1 - 0.999 ** t)) + 1e-8)
    prediction = np.argmax(logits, axis=1).reshape(features.shape[:2])
    target = np.broadcast_to(labels[:, None], prediction.shape)
    prior = int(np.argmax(counts))
    controls = {str(k): metrics(target.ravel(), np.full(target.size, k)) for k in range(3)}
    controls["train_prior"] = {"class": prior, **controls[str(prior)]}
    result = {"method": method, "epochs": 32, "seed": 81731, "loss_trace": trace,
              "unique_time_cuts": len(features), "channel_examples": len(y),
              "shared_weights": True, "shared_normalizer": True,
              "dependence": "one short recording; channel examples and time cuts are not independent replications",
              "optimizer": {"name": "full_batch_adam", "learning_rate": 0.003, "betas": [0.9, 0.999],
                            "epsilon": 1e-8, "l2_weights": 1e-4, "bias_penalty": False,
                            "class_weights": class_weights.tolist()},
              "normalization": "one featurewise mean and std over all selected windows and channels; std floor 1e-6",
              "loss_decreased": trace[-1] < trace[0], "fit_only": metrics(target.ravel(), prediction.ravel()),
              "per_channel": [metrics(labels, prediction[:, i]) for i in range(features.shape[1])],
              "controls": controls, "class_counts_windows": counts.tolist(),
              "parameters": sum(p.size for p in params), "classifier_macs": 12 if method == "energy" else 23264,
              "history_samples_per_channel": 9600, "history_seconds": 0.2,
              "cost_excludes": "frontend, normalization, softmax; not a board measurement"}
    arrays = {"mean": mean, "std": std, "predictions": prediction.astype(np.uint8),
              "loss_trace": np.asarray(trace), **{f"parameter_{i}": p for i, p in enumerate(params)}}
    return arrays, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "energy", "mlp", "selection"))
    parser.add_argument("--wave")
    parser.add_argument("--verification-report")
    parser.add_argument("--verification-sha256")
    parser.add_argument("--prepared-npz")
    parser.add_argument("--prepare-report")
    parser.add_argument("--prepare-report-sha256")
    parser.add_argument('--qualification-report')
    parser.add_argument('--qualification-sha256')
    parser.add_argument('--metadata-dir')
    parser.add_argument('--energy-report')
    parser.add_argument('--energy-sha256')
    parser.add_argument('--mlp-report')
    parser.add_argument('--mlp-sha256')
    parser.add_argument("--output-npz")
    parser.add_argument("--output-json")
    command_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(command_args)
    if not args.stage:
        print(json.dumps({"mode": "dry_run", "source_opened": False}))
        return 0
    if args.stage == 'selection':
        required = (args.wave, args.verification_report, args.verification_sha256, args.qualification_report, args.qualification_sha256, args.metadata_dir, args.energy_report, args.energy_sha256, args.mlp_report, args.mlp_sha256)
    else:
        required = (args.wave, args.verification_report, args.verification_sha256) if args.stage == "prepare" else (args.prepared_npz, args.prepare_report, args.prepare_report_sha256)
    if not all((*required, args.output_npz, args.output_json)):
        parser.error("stage requires its source, pinned report SHA and both output paths")
    try:
        npz_path, json_path = qualifier._output_path(args.output_npz), qualifier._output_path(args.output_json)
        if npz_path == json_path:
            raise ValueError("outputs must be distinct")
        report_fd = os.open(json_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except (OSError, ValueError) as exc:
        print(f"output preflight failed: {exc}", file=sys.stderr)
        return 1
    start = time.monotonic()
    result = {"schema": SCHEMA, "stage": args.stage, "complete": False, "source_recording": RECORDING,
              "scope": "training-only feasibility; not generalization, role, radio, or MCU evidence",
              "model_training": False, "eval_data_opened": False,
              "argv": [str(Path(__file__).absolute()), *command_args]}
    if args.stage == 'selection':
        result.update(source_recording=R2_RECORDING, scope='frozen-model recording-two selection; not role or physical-sync evidence',
                      model_evaluation=None, selection_audio_opened=None, selection_labels_accessed=True, recording3_opened=False,
                      evaluation_on_failure='unknown if inference failed after beginning',
                      selection_audio_access_on_failure='unknown if evaluation failed after opening')
    created = False
    code = 1
    before = None
    after = None
    try:
        before = provenance()
        if args.stage == "prepare":
            arrays, details = prepare(args.wave, args.verification_report, args.verification_sha256)
        elif args.stage == 'selection':
            arrays, details = selection(args.wave, args.verification_report, args.verification_sha256,
                                        args.qualification_report, args.qualification_sha256, args.metadata_dir,
                                        args.energy_report, args.energy_sha256, args.mlp_report, args.mlp_sha256)
            details.update(selection_audio_opened=True, model_evaluation=True)
        else:
            prepared = load_prepared(args.prepared_npz, args.prepare_report, args.prepare_report_sha256)
            result["model_training"] = True
            arrays, details = fit(prepared["features"], prepared["labels"], args.stage)
            details.update(prepared_npz=str(Path(args.prepared_npz).absolute()),
                           prepare_report=str(Path(args.prepare_report).absolute()), prepare_report_sha256=args.prepare_report_sha256)
        after = provenance()
        if before != after:
            raise ValueError("provenance changed during stage")
        fd = os.open(npz_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        created = True
        with os.fdopen(fd, "wb") as out:
            np.savez_compressed(out, **arrays)
        raw = Path(npz_path).read_bytes()
        result.update(details, complete=True, npz_artifact={"path": npz_path, "sha256": sha(raw), "size_bytes": len(raw)})
        if args.stage == 'selection':
            result.pop('selection_audio_access_on_failure', None); result.pop('evaluation_on_failure', None)
        code = 0
    except Exception as exc:
        result["terminal_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        if created:
            result["orphan_npz_path"] = npz_path
    try:
        result["provenance"] = before
        result["provenance_after"] = after
        result["provenance_unchanged"] = before is not None and before == after
        result["elapsed_seconds"] = time.monotonic() - start
        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(report_fd, "w", encoding="utf-8") as out:
            json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
    except Exception as exc:
        print(f"report write failed: {exc}; possible NPZ: {npz_path if created else 'none'}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
