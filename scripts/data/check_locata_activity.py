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


def qualify(wave, report, report_sha):
    """Return qualification arrays and JSON-safe summaries for one verified WAV."""
    start = time.monotonic()
    minima = np.full(front.CHANNELS, np.inf)
    maxima = np.full(front.CHANNELS, -np.inf)
    squares = np.zeros(front.CHANNELS)
    over_one = np.zeros(front.CHANNELS, dtype=np.int64)
    count = 0
    with front.VerifiedLocataWave(wave, report, expected_verification_sha256=report_sha) as reader:
        for block in reader.iter_blocks():
            count += len(block)
            minima = np.minimum(minima, block.min(axis=0))
            maxima = np.maximum(maxima, block.max(axis=0))
            with np.errstate(over="ignore", invalid="ignore"):
                squares += np.sum(block * block, axis=0)
            over_one += np.count_nonzero(np.abs(block) > 1, axis=0)
        if count != front.FRAMES or not np.isfinite(squares).all():
            raise ValueError("invalid sample count or RMS overflow")
        endpoints = np.arange(12000, front.FRAMES, 960, dtype=np.int64)
        if len(endpoints) < 5:
            raise ValueError("fewer than five endpoints")
        cuts = endpoints[np.linspace(0, len(endpoints) - 1, 5, dtype=np.int64)]
        features = np.empty((5, front.CHANNELS, 724), dtype=np.float32)
        for i, cut in enumerate(cuts):
            block = reader.history(int(cut), range(front.CHANNELS))
            for channel in range(front.CHANNELS):
                features[i, channel] = front.activity_features(block[:, channel])
        wave_sha = reader.wave_sha256
    labels = load_labels()
    target = labels[0] + labels[1]
    if len(target) != front.FRAMES or np.any(target > 2):
        raise ValueError("invalid activity target")
    totals = np.bincount(target, minlength=3)
    result = {
        "schema": "autorole.locata_activity_qualification.v1", "complete": True,
        "pcm_samples_decoded": True, "features_computed": True, "model_training": False,
        "eval_data_opened": False, "source_recording": "dev/task4/recording1/dicit",
        "scope": "recording-one source and causal frontend qualification; no model fitting or performance evaluation",
        "frames": count, "channels": front.CHANNELS, "sample_rate_hz": front.RATE,
        "channel_min": minima.tolist(), "channel_max": maxima.tolist(),
        "channel_rms": np.sqrt(squares / count).tolist(), "channel_abs_gt_one_count": over_one.tolist(),
        "endpoint_count": len(endpoints), "endpoint_target_counts": np.bincount(target[endpoints], minlength=3).tolist(),
        "source_transition_counts": [int(np.count_nonzero(v[1:] != v[:-1])) for v in labels],
        "full_interval_target_counts": totals.tolist(), "full_interval_prevalence": (totals / count).tolist(),
        "cuts": cuts.tolist(), "features_shape": list(features.shape), "evaluator_only_labels": True,
        "verification_report_path": str(Path(report).absolute()), "verification_report_sha256": report_sha,
        "wave_path": str(Path(wave).absolute()), "wave_sha256": wave_sha,
        "activity_metadata_sha256": ACTIVITY_SHA, "zip_metadata_sha256": DIRECTORY_SHA,
        "elapsed_seconds": time.monotonic() - start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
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
    parser.add_argument("--actual", action="store_true")
    parser.add_argument("--wave")
    parser.add_argument("--verification-report")
    parser.add_argument("--verification-sha256")
    parser.add_argument("--output-npz")
    parser.add_argument("--output-json")
    args = parser.parse_args(argv)
    if not args.actual:
        print(json.dumps({"mode": "dry_run", "scope": "verified recording-one qualification only"}))
        return 0
    if not all((args.wave, args.verification_report, args.verification_sha256, args.output_npz, args.output_json)):
        parser.error("--actual requires wave, verification report and SHA, and both outputs")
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
    result = {"schema": "autorole.locata_activity_qualification.v1", "complete": False,
              "source_recording": "dev/task4/recording1/dicit", "model_training": False,
              "eval_data_opened": False, "verification_report_path": str(Path(args.verification_report).absolute()),
              "verification_report_sha256": args.verification_sha256, "wave_path": str(Path(args.wave).absolute())}
    exit_code = 1
    npz_created = False
    try:
        arrays, qualified = qualify(args.wave, args.verification_report, args.verification_sha256)
        npz_fd = os.open(npz_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        npz_created = True
        with os.fdopen(npz_fd, "wb") as out:
            np.savez_compressed(out, **arrays)
        raw = Path(npz_path).read_bytes()
        result.update(qualified)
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
