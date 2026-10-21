"""Qualify the verified recording-one source and causal frontend, without training."""
import argparse
import base64
import binascii
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import zipfile
import zlib
import warnings
from datetime import date

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from autorole.data import locata_activity_features as front

ACTIVITY = ROOT / "outputs/p1r_spatial/locata_activity_metadata_v1.json"
DIRECTORY = ROOT / "outputs/p1r_spatial/locata_zip_metadata_v1.json"
ACTIVITY_SHA = "fcd325820e4f2d47ba1a297d542416af04b95adeadc6299f751ece174cb37c3b"
DIRECTORY_SHA = "2446ce868d5df9a0c0bfc8947001a48c0eaf8476f163badb2509e375619880ff"
PREFIX = "dev/task4/recording1/dicit/"
NAMES = (PREFIX + "VAD_dicit_talker1.txt", PREFIX + "VAD_dicit_talker2.txt")
R2_HEADER = ROOT / 'outputs/p1r_spatial/locata_recording2_header_v1/chunk_1.json'
R2_HEADER_SHA = 'a6bd07f09a4500b036f6e24916a4eceb320c03b7efd89a1856b44ae15134b5ef'
R2_METADATA_QUALIFICATION = ROOT / 'outputs/p1r_spatial/locata_recording2_metadata_qualification_v1.json'
R2_METADATA_QUALIFICATION_SHA = 'b009e91878c3d42fd0b2c19cd082883f23fcb6f8393ea43c7a4845230e46ec5e'
R2_PREFIX = 'dev/task4/recording2/dicit/'
R2_NAMES = tuple(R2_PREFIX + x for x in ('VAD_dicit_talker2.txt', 'VAD_dicit_talker5.txt', 'required_time.txt', 'audio_array_timestamps_dicit.txt'))
CLOCK_HEADER = b'year month day hour minute second'


def _inflate_member(item):
    compressed = item['compressed']
    if len(compressed) != item['compressed_bytes'] or item['expanded_bytes'] > 100 * 1024 * 1024:
        raise ValueError('invalid compressed or expanded size')
    decoder = zlib.decompressobj(-15); output = bytearray(); crc = 0
    for pos in range(0, len(compressed), 65536):
        pending = compressed[pos:pos + 65536]
        while pending:
            chunk = decoder.decompress(pending, 65536); pending = decoder.unconsumed_tail
            output.extend(chunk); crc = binascii.crc32(chunk, crc)
            if len(output) > item['expanded_bytes'] or decoder.unused_data:
                raise ValueError('oversized or trailing deflate data')
    if not decoder.eof or len(output) != item['expanded_bytes'] or f'{crc & 0xffffffff:08x}' != item['crc32']:
        raise ValueError('deflate length, EOF or CRC mismatch')
    return output


def _clock_values(raw, *, required=False, origin=None):
    stream = io.BytesIO(raw); header = stream.readline()
    expected = CLOCK_HEADER + (b' valid_flag' if required else b'')
    if not header or header.split() != expected.split():
        raise ValueError('invalid clock header')
    width = 7 if required else 6
    batches = []
    while True:
        lines = []
        for _ in range(16384):
            line = stream.readline()
            if not line: break
            if len(line.split()) != width:
                raise ValueError('invalid clock row width')
            lines.append(line)
        if not lines: break
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            values = np.fromstring(b''.join(lines).decode('ascii'), sep=' ', dtype=np.float64)
        if values.size != len(lines) * width: raise ValueError('invalid clock fields')
        batches.append(values.reshape(-1, width))
    if not batches: raise ValueError('empty clock')
    a = np.concatenate(batches)
    del batches, values, lines, stream
    if not np.isfinite(a).all() or not np.equal(a[:, :5], np.floor(a[:, :5])).all():
        raise ValueError('invalid calendar')
    if np.any((a[:, 3] < 0) | (a[:, 3] > 23) | (a[:, 4] < 0) | (a[:, 4] > 59) | (a[:, 5] < 0) | (a[:, 5] >= 60)):
        raise ValueError('clock field out of range')
    boundaries = np.flatnonzero(np.any(a[1:, :3] != a[:-1, :3], axis=1)) + 1
    starts = np.concatenate(([0], boundaries)); ends = np.concatenate((boundaries, [len(a)]))
    days = np.empty(len(a), dtype=np.int64)
    for start, end in zip(starts, ends):
        days[start:end] = date(*(int(v) for v in a[start, :3])).toordinal()
    if origin is None: origin = int(days[0])
    if np.any(np.abs(days-origin) > 100000): raise ValueError('calendar span overflow')
    ns = ((days-origin)*86400 + a[:, 3].astype(np.int64)*3600 + a[:, 4].astype(np.int64)*60)*1000000000 + np.rint(a[:, 5]*1e9).astype(np.int64)
    flags = None
    if required:
        if np.any((a[:, 6] != 0) & (a[:, 6] != 1)): raise ValueError('invalid validity flag')
        flags = a[:, 6].astype(np.uint8)
    return ns, flags, origin


def qualify_recording2_metadata(directory, result, *, frames=3006464):
    from autorole.data import locata_audio_source as source
    header = _pinned_json(R2_HEADER, R2_HEADER_SHA)
    w = header['wave_header']
    if not header['complete'] or (w['frames'], w['sample_rate_hz'], w['channels'], w['data_offset']) != (3006464, 48000, 15, 192):
        raise ValueError('recording-two header mismatch')
    members = source.retained_recording2_metadata(directory)
    if len(members) != 4 or {m['name'] for m in members} != set(R2_NAMES): raise ValueError('selected member set mismatch')
    decoded = {}; descriptors = []
    result['verified_members'] = descriptors
    for item in members:
        if item['directory_sha256'] != DIRECTORY_SHA: raise ValueError('directory identity mismatch')
        if item['name'] in R2_NAMES[:2]: result['selection_labels_accessed'] = True
        body = _inflate_member(item); decoded[item['name']] = body
        descriptors.append({k: item[k] for k in ('name', 'compressed_bytes', 'expanded_bytes', 'crc32', 'directory_sha256', 'reports')} | {'compressed_sha256': _sha(item['compressed']), 'expanded_sha256': _sha(body)})
    result['selection_labels_parsed'] = True
    labels = [parse_vad(decoded[name], frames) for name in R2_NAMES[:2]]
    sample, _, origin = _clock_values(decoded[R2_NAMES[3]])
    required, flags, _ = _clock_values(decoded[R2_NAMES[2]], required=True, origin=origin)
    if len(sample) != frames or len(sample) < 2 or np.any(np.diff(sample) <= 0): raise ValueError('invalid sample clock length or ordering')
    residual = np.abs(sample - (sample[0] + (np.arange(frames, dtype=np.int64)*62500 + 1)//3))
    if np.any(residual > 2): raise ValueError('sample clock grid mismatch')
    differences = np.diff(required)
    if np.any(differences < 0): raise ValueError('reference clock decreases')
    valid = flags.astype(bool); inside = (required >= sample[0]) & (required <= sample[-1])
    target = labels[0] + labels[1]
    return {'complete': True, 'selected_members': descriptors, 'frames': frames, 'sample_rate_hz': 48000,
            'vad_source_ids': [2, 5], 'vad_lengths': [len(x) for x in labels],
            'vad_positive_counts': [int(x.sum()) for x in labels], 'vad_transitions': [int(np.count_nonzero(x[1:] != x[:-1])) for x in labels],
            'target_counts': np.bincount(target, minlength=3).tolist(),
            'sample_clock': {'rows': len(sample), 'grid_max_residual_ns': int(residual.max()), 'grid_tolerance_ns': 2},
            'required_time': {'rows': len(required), 'duplicate_adjacent_rows': int(np.count_nonzero(differences == 0)), 'valid_rows': int(valid.sum()), 'valid_inside_sample_interval': int(np.count_nonzero(valid & inside)), 'valid_before_sample_start': int(np.count_nonzero(valid & (required < sample[0]))), 'valid_after_sample_end': int(np.count_nonzero(valid & (required > sample[-1]))), 'max_gap_ns': int(differences.max()) if len(differences) else 0},
            'recording2_header_sha256': R2_HEADER_SHA, 'clock_admitted_as_physical_sync': False}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _pinned_json(path, expected):
    raw = path.read_bytes()
    if _sha(raw) != expected:
        raise ValueError("retained metadata SHA mismatch")
    return json.loads(raw)


def cached_archive(directory, attempts):
    """Replay only retained, individually verified HTTP byte ranges."""
    chunks = []
    total = directory["archive_bytes"]
    for attempt in [*directory["attempts"], *attempts]:
        body = base64.b64decode(attempt["body_base64"], validate=True)
        start, end = attempt["start"], attempt["end"]
        if (attempt["status"] != 206 or not 0 <= start <= end < total
                or len(body) != attempt["bytes"] or len(body) != end - start + 1
                or _sha(body) != attempt["body_sha256"]
                or attempt["headers"]["Content-Range"] != f"bytes {start}-{end}/{total}"):
            raise ValueError("invalid retained range")
        chunks.append((start, end, body))

    class CachedOnly(io.RawIOBase):
        def __init__(self):
            self.position = 0

        def seek(self, offset, whence=0):
            self.position = (0 if whence == 0 else self.position if whence == 1 else total) + offset
            if self.position < 0:
                raise ValueError("negative archive position")
            return self.position

        def tell(self):
            return self.position

        def read(self, size=-1):
            if size < 0:
                size = total - self.position
            for start, end, body in chunks:
                if start <= self.position and self.position + size <= end + 1:
                    value = body[self.position - start:self.position - start + size]
                    self.position += size
                    return value
            raise ValueError("archive requested an unretained range")

        def seekable(self):
            return True

    return zipfile.ZipFile(CachedOnly())


def parse_vad(body, frames):
    """Accept only a VAD header and exactly one binary value per sample."""
    header, separator, payload = body.partition(b"\n")
    if not separator or header.strip() != b"VAD":
        raise ValueError("invalid VAD header")
    tokens = payload.split()
    if len(tokens) != frames or any(token not in (b"0", b"1") for token in tokens):
        raise ValueError("invalid VAD values or sample count")
    return np.fromiter((token == b"1" for token in tokens), dtype=np.uint8, count=frames)


def load_labels():
    activity = _pinned_json(ACTIVITY, ACTIVITY_SHA)
    directory = _pinned_json(DIRECTORY, DIRECTORY_SHA)
    if not activity.get("complete") or activity.get("parent_sha256") != DIRECTORY_SHA or not directory.get("complete"):
        raise ValueError("incomplete metadata provenance")
    members = {row["name"]: row for row in activity["members"]}
    labels = []
    with cached_archive(directory, activity["new_attempts"]) as archive:
        for name in NAMES:
            row = members[name]
            info = archive.getinfo(name)
            if info.file_size != row["bytes"] or info.file_size > 16 * 1024 * 1024:
                raise ValueError("VAD member size mismatch")
            body = archive.read(info)
            if (len(body) != row["bytes"] or _sha(body) != row["sha256"]
                    or f"{binascii.crc32(body) & 0xffffffff:08x}" != row["crc32"]
                    or not row["crc_verified"] or info.CRC != int(row["crc32"], 16)):
                raise ValueError("VAD member integrity mismatch")
            labels.append(parse_vad(body, front.FRAMES))
    return labels


def load_recording2_labels(directory):
    from autorole.data import locata_audio_source as source
    qualification = _pinned_json(R2_METADATA_QUALIFICATION, R2_METADATA_QUALIFICATION_SHA)
    if (not qualification.get('complete') or not qualification.get('selection_labels_parsed')
            or qualification.get('frames') != 3006464 or qualification.get('vad_source_ids') != [2, 5]
            or qualification.get('recording2_header_sha256') != R2_HEADER_SHA):
        raise ValueError('recording-two metadata qualification mismatch')
    members = source.retained_recording2_metadata(directory)
    recorded = {row['name']: row for row in qualification['selected_members']}
    if len(members) != 4 or set(recorded) != set(R2_NAMES) or {m['name'] for m in members} != set(R2_NAMES):
        raise ValueError('recording-two selected members mismatch')
    by_name = {m['name']: m for m in members}
    for item in members:
        saved = recorded[item['name']]
        if (item['directory_sha256'] != DIRECTORY_SHA or saved['directory_sha256'] != DIRECTORY_SHA
                or item['reports'] != saved['reports'] or _sha(item['compressed']) != saved['compressed_sha256']
                or any(item[k] != saved[k] for k in ('compressed_bytes', 'expanded_bytes', 'crc32'))):
            raise ValueError('recording-two retained member identity mismatch')
    labels = []
    for name in R2_NAMES[:2]:
        body = _inflate_member(by_name[name])
        if _sha(body) != recorded[name]['expanded_sha256']: raise ValueError('recording-two VAD SHA mismatch')
        labels.append(parse_vad(body, 3006464))
    return labels


def qualify(wave, report, report_sha, *, recording=1, metadata_dir=None):
    """Return qualification arrays and JSON-safe summaries for one verified WAV."""
    start = time.monotonic()
    minima = np.full(front.CHANNELS, np.inf)
    maxima = np.full(front.CHANNELS, -np.inf)
    squares = np.zeros(front.CHANNELS)
    over_one = np.zeros(front.CHANNELS, dtype=np.int64)
    count = 0
    # Bind metadata before opening PCM. The reader independently pins whole-WAV verification.
    labels = load_recording2_labels(metadata_dir) if recording == 2 else None
    with front.VerifiedLocataWave(wave, report, expected_verification_sha256=report_sha, recording=recording) as reader:
        for block in reader.iter_blocks():
            count += len(block)
            minima = np.minimum(minima, block.min(axis=0))
            maxima = np.maximum(maxima, block.max(axis=0))
            with np.errstate(over="ignore", invalid="ignore"):
                squares += np.sum(block * block, axis=0)
            over_one += np.count_nonzero(np.abs(block) > 1, axis=0)
        if count != reader.frames or not np.isfinite(squares).all():
            raise ValueError("invalid sample count or RMS overflow")
        endpoints = np.arange(12000, reader.frames, 960, dtype=np.int64)
        if len(endpoints) < 5:
            raise ValueError("fewer than five endpoints")
        cuts = endpoints[np.linspace(0, len(endpoints) - 1, 5, dtype=np.int64)]
        features = np.empty((5, front.CHANNELS, 724), dtype=np.float32)
        for i, cut in enumerate(cuts):
            block = reader.history(int(cut), range(front.CHANNELS))
            for channel in range(front.CHANNELS):
                features[i, channel] = front.activity_features(block[:, channel])
        wave_sha = reader.wave_sha256
    if labels is None: labels = load_labels()
    target = labels[0] + labels[1]
    if len(target) != count or np.any(target > 2):
        raise ValueError("invalid activity target")
    totals = np.bincount(target, minlength=3)
    result = {
        "schema": "autorole.locata_activity_qualification.v1", "complete": True,
        "pcm_samples_decoded": True, "features_computed": True, "model_training": False,
        "eval_data_opened": False, "source_recording": f"dev/task4/recording{recording}/dicit",
        "scope": ("recording-one source and causal frontend qualification; no model fitting or performance evaluation" if recording == 1 else "recording-two source and causal frontend qualification; no model fitting or performance evaluation"),
        "frames": count, "channels": front.CHANNELS, "sample_rate_hz": front.RATE,
        "channel_min": minima.tolist(), "channel_max": maxima.tolist(),
        "channel_rms": np.sqrt(squares / count).tolist(), "channel_abs_gt_one_count": over_one.tolist(),
        "endpoint_count": len(endpoints), "endpoint_target_counts": np.bincount(target[endpoints], minlength=3).tolist(),
        "source_transition_counts": [int(np.count_nonzero(v[1:] != v[:-1])) for v in labels],
        "full_interval_target_counts": totals.tolist(), "full_interval_prevalence": (totals / count).tolist(),
        "cuts": cuts.tolist(), "features_shape": list(features.shape), "evaluator_only_labels": True,
        "verification_report_path": str(Path(report).absolute()), "verification_report_sha256": report_sha,
        "wave_path": str(Path(wave).absolute()), "wave_sha256": wave_sha,
        "activity_metadata_sha256": R2_METADATA_QUALIFICATION_SHA if recording == 2 else ACTIVITY_SHA, "zip_metadata_sha256": DIRECTORY_SHA,
        "elapsed_seconds": time.monotonic() - start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if recording == 2:
        result.update(selection_labels_accessed=True, selection_audio_opened=True, model_evaluation=False,
                      recording3_opened=False, physical_sync_proven=False)
    return {"cuts": cuts, "features": features}, result


def provenance():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            return f"unavailable: {type(exc).__name__}"
    return {
        "head": git("rev-parse", "HEAD"),
        "status": git("status", "--porcelain=v1", "--untracked-files=all"),
        "instrument_sha256": _sha(Path(__file__).read_bytes()),
        "frontend_sha256": _sha(Path(front.__file__).read_bytes()),
        "task_config_sha256": _sha((ROOT / "configs/tasks/locata_native_activity.yaml").read_bytes()),
    }


def _output_path(value):
    path = os.path.abspath(value)
    parent = os.path.dirname(path)
    if os.path.realpath(parent) != parent or not os.path.isdir(parent) or os.path.lexists(path):
        raise ValueError("output parent must exist without symlinks and output must not exist")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--actual", action="store_true")
    modes.add_argument("--qualify-recording2-metadata", action="store_true")
    modes.add_argument("--qualify-recording2-pcm", action="store_true")
    parser.add_argument("--metadata-dir")
    parser.add_argument("--wave")
    parser.add_argument("--verification-report")
    parser.add_argument("--verification-sha256")
    parser.add_argument("--output-npz")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    if args.qualify_recording2_metadata:
        if not args.metadata_dir or not args.output_json or any((args.wave, args.verification_report, args.verification_sha256, args.output_npz)):
            parser.error('recording-two metadata mode requires only --metadata-dir and --output-json')
        try:
            path = _output_path(args.output_json)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except (OSError, ValueError) as exc:
            print(f'output preflight failed: {exc}', file=sys.stderr); return 1
        started = time.monotonic()
        result = {'schema': 'autorole.locata_recording2_metadata_qualification.v1', 'complete': False,
                  'source_recording': 'dev/task4/recording2/dicit', 'selection_labels_accessed': False, 'selection_labels_parsed': False,
                  'pcm_samples_decoded': False, 'model_training': False, 'model_evaluation': False,
                  'recording3_opened': False}
        try:
            result.update(qualify_recording2_metadata(args.metadata_dir, result))
        except Exception as exc:
            result['terminal_error'] = f'{type(exc).__name__}: {str(exc)[:500]}'
        result['provenance'] = provenance()
        from autorole.data import locata_audio_source as source
        result['provenance']['metadata_collector_sha256'] = _sha(Path(source.__file__).read_bytes())
        result['elapsed_seconds'] = time.monotonic() - started
        result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            json.dump(result, out, sort_keys=True, indent=2, allow_nan=False); out.write('\n')
        return 0 if result['complete'] else 1
    if not args.actual and not args.qualify_recording2_pcm:
        print(json.dumps({"mode": "dry_run", "scope": "verified recording-one qualification only"}))
        return 0
    if not all((args.wave, args.verification_report, args.verification_sha256, args.output_npz, args.output_json)):
        parser.error("--actual requires wave, verification report and SHA, and both outputs")
    if args.qualify_recording2_pcm and not args.metadata_dir:
        parser.error('recording-two PCM mode requires --metadata-dir')
    try:
        npz_path = _output_path(args.output_npz)
        json_path = _output_path(args.output_json)
        if npz_path == json_path:
            raise ValueError("outputs must be distinct")
        report_fd = os.open(json_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except (OSError, ValueError) as exc:
        print(f"output preflight failed: {exc}", file=sys.stderr)
        return 1
    started = time.monotonic()
    recording = 2 if args.qualify_recording2_pcm else 1
    result = {"schema": "autorole.locata_activity_qualification.v1", "complete": False,
              "source_recording": f"dev/task4/recording{recording}/dicit", "model_training": False,
              "eval_data_opened": False, "verification_report_path": str(Path(args.verification_report).absolute()),
              "verification_report_sha256": args.verification_sha256, "wave_path": str(Path(args.wave).absolute())}
    if recording == 2:
        result.update(selection_labels_accessed=True, model_evaluation=False, recording3_opened=False,
                      physical_sync_proven=False, selection_audio_access_on_failure='unknown if scan failed after opening')
    exit_code = 1
    npz_created = False
    try:
        if recording == 2:
            arrays, qualified = qualify(args.wave, args.verification_report, args.verification_sha256, recording=2, metadata_dir=args.metadata_dir)
        else:
            arrays, qualified = qualify(args.wave, args.verification_report, args.verification_sha256)
        npz_fd = os.open(npz_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        npz_created = True
        with os.fdopen(npz_fd, "wb") as out:
            np.savez_compressed(out, **arrays)
        raw = Path(npz_path).read_bytes()
        result.update(qualified)
        if recording == 2: result.pop('selection_audio_access_on_failure', None)
        result["npz_artifact"] = {"path": npz_path, "sha256": _sha(raw), "size_bytes": len(raw)}
        exit_code = 0
    except Exception as exc:
        result["complete"] = False
        result["terminal_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        if npz_created:
            result["orphan_npz_path"] = npz_path
    try:
        result["provenance"] = provenance()
        result["elapsed_seconds"] = time.monotonic() - started
        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(report_fd, "w", encoding="utf-8") as out:
            json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
    except Exception as exc:
        print(f"could not write qualification report: {exc}; "
              f"new NPZ may remain at {npz_path if npz_created else 'none'}", file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
