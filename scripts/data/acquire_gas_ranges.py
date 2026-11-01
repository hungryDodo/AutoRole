"""Prepared one-use range transfer; a NEW scoped owner reply is required.

No old partial is resumed. Checkpoints document a fresh operation; an uncertain
or failed operation cannot automatically restart. Transport success is not ZIP
catalogue or native-data admission. Linux/main-thread SIGALRM and a separate
hard-stop launcher are required for the proposed live operation.
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data import gas_range_protocol as policy
from scripts.data.acquire_gas_full_archive import canonical_open, operation_deadline
from scripts.data.audit_sensorscope_metadata import establish_resources, resource_gate

SCOPE = "uci251_one_identity_bound_range_operation_v1"


def validate_authorization(authorization):
    if (type(authorization) is not dict or authorization.get("source") != "explicit_owner_reply"
            or authorization.get("scope") != SCOPE
            or type(authorization.get("quoted_reply")) is not str or not authorization["quoted_reply"].strip()
            or authorization.get("old_partials_preserved") is not True
            or authorization.get("no_automatic_retry") is not True):
        raise ValueError("NEW explicit owner range-operation authorization is required")
    for field, expected in (("maximum_requests", policy.MAX_REQUESTS),
                            ("maximum_body_bytes", policy.MAX_BYTES),
                            ("maximum_seconds", policy.WALL_SECONDS)):
        if type(authorization.get(field)) is not int or authorization[field] != expected:
            raise ValueError("owner range-operation budget differs: " + field)
    operation_id = authorization.get("operation_id")
    if (type(operation_id) is not str or not 1 <= len(operation_id) <= 128
            or not operation_id.isascii() or any(not (c.isalnum() or c in "_-") for c in operation_id)):
        raise ValueError("owner authorization needs an operation ID")
    for field in ("authorized_destination", "authorized_evidence_dir"):
        value = authorization.get(field)
        if type(value) is not str or str(Path(value).resolve()) != value:
            raise ValueError("owner authorization needs exact absolute paths")


def fsync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(directory)
    finally: os.close(directory)


def durable_json(folder, name, value, *, replace=False):
    """Commit small metadata, including its directory entry, before proceeding."""
    target = folder / name
    if not replace and target.exists():
        raise ValueError("immutable operation record already exists")
    temporary = folder / ("." + name + ".next")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, target)
    fsync_directory(folder)


def acquire_ranges(destination, evidence_dir, authorization, *, opener=canonical_open,
                   disk_usage=shutil.disk_usage, clock=time.monotonic):
    """One fresh contiguous range operation, never an implicit recovery/retry."""
    validate_authorization(authorization)
    destination, evidence_dir = Path(destination), Path(evidence_dir)
    if (str(destination.resolve()) != authorization["authorized_destination"]
            or str(evidence_dir.resolve()) != authorization["authorized_evidence_dir"]):
        raise ValueError("owner authorization paths differ; one operation only")
    if destination.resolve() == evidence_dir.resolve():
        raise ValueError("body destination and evidence directory must differ")
    if destination.exists() or not destination.parent.is_dir() or evidence_dir.exists() or not evidence_dir.parent.is_dir():
        raise ValueError("fresh destination and one-use evidence directory required")
    if destination.parent.stat().st_mode & 0o077:
        raise ValueError("destination parent must be private")
    if disk_usage(destination.parent).free < policy.MIN_FREE:
        raise ValueError("at least9GiB free required; no automatic cleanup")
    resolved = destination.resolve()
    if resolved.is_relative_to(ROOT):
        import subprocess
        if subprocess.run(["git", "check-ignore", "--quiet", "--no-index", "--", str(resolved.relative_to(ROOT))], cwd=ROOT).returncode:
            raise ValueError("repository body destination must be Git-ignored")
    os.mkdir(evidence_dir, 0o700)
    fsync_directory(evidence_dir.parent)
    result = dict(complete=False, transport_complete=False, url=policy.URL, archive_path=str(resolved),
                  evidence_dir=str(evidence_dir.resolve()), requests_consumed=0, application_returned_bytes=0,
                  retained_bytes=0,
                  unexpected_bytes=0, total=None, etag=None, member_bodies_opened=0,
                  native_admission=False, native_transport_qualified=False, additional_retry_allowed=False,
                  byte_scope="application-returned body bytes only; not headers/TLS/socket-prefetch/network traffic")
    digest = hashlib.sha256(); returned_digest = hashlib.sha256(); started = clock(); pending = None
    durable = (0, digest.hexdigest())

    def remaining():
        value = policy.WALL_SECONDS - (clock() - started)
        if value <= 0: raise TimeoutError("whole range-operation deadline")
        return value

    def checkpoint(status):
        synced = durable
        observed = destination.stat().st_size if destination.exists() else 0
        durable_json(evidence_dir, "checkpoint.json", dict(status=status, pending_request=pending,
                     url=policy.URL, total=result["total"], etag=result["etag"],
                     requests_consumed=result["requests_consumed"], application_returned_bytes=result["application_returned_bytes"],
                     retained_bytes=result["retained_bytes"], observed_retained_bytes=observed,
                     sha256=digest.hexdigest() if observed == result["retained_bytes"] else None,
                     durable_prefix_bytes=synced[0], durable_prefix_sha256=synced[1],
                     uncertain_retained_suffix_bytes=max(0, observed-synced[0]),
                     bookkeeping_consistent=observed == result["retained_bytes"],
                     durable_prefix_valid_for_observed_file=observed >= synced[0],
                     automatic_restart_allowed=False), replace=True)

    def sync_body(target):
        nonlocal durable
        os.fsync(target.fileno())
        durable = (result["retained_bytes"], digest.hexdigest())

    def count(chunk, requested):
        if type(chunk) is not bytes: raise ValueError("binary read(n) contract required")
        result["application_returned_bytes"] += len(chunk)
        returned_digest.update(chunk)
        if len(chunk) > requested or result["application_returned_bytes"] > policy.MAX_BYTES:
            raise ValueError("read(n) or authorized body-byte budget violated")

    def write_all(target, chunk):
        view = memoryview(chunk)
        while view:
            remaining(); written = target.write(view)
            if not written: raise OSError("body write made no progress")
            digest.update(view[:written]); result["retained_bytes"] += written; view = view[written:]

    try:
        with operation_deadline(policy.WALL_SECONDS):
            durable_json(evidence_dir, "operation.json", dict(authorization=authorization, destination=str(resolved),
                         maximum_object_bytes=policy.MAX_OBJECT_BYTES, range_chunk_bytes=policy.CHUNK_BYTES,
                         scope="fresh transfer only; old partials untouched; Linux/main-thread deadline plus external hard stop required"))
            fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb", buffering=0) as target:
                sync_body(target); fsync_directory(destination.parent)
                while result["total"] is None or result["retained_bytes"] < result["total"]:
                    remaining()
                    if result["requests_consumed"] >= policy.MAX_REQUESTS: raise ValueError("request budget exhausted")
                    spec = policy.request_spec(result["retained_bytes"], total=result["total"], etag=result["etag"])
                    headers = {"Accept-Encoding": "identity", "Range": f"bytes={spec.start}-{spec.end}"}
                    if spec.etag is not None: headers["If-Range"] = spec.etag
                    index = result["requests_consumed"]; pending = index
                    result["requests_consumed"] += 1
                    durable_json(evidence_dir, f"request{index:04d}.json", dict(index=index, headers=headers,
                                 start=spec.start, end=spec.end, total=spec.total, etag=spec.etag,
                                 retained_before=result["retained_bytes"], sha256_before=digest.hexdigest()))
                    checkpoint("request_reserved")
                    request = urllib.request.Request(policy.URL, headers=headers, method="GET")
                    with opener(request, timeout=min(policy.SOCKET_TIMEOUT, remaining())) as response:
                        metadata = policy.validate_response(spec, status=response.status, url=response.url, headers=response.headers)
                        result["total"], result["etag"] = metadata["total"], metadata["etag"]
                        durable_json(evidence_dir, f"headers{index:04d}.json", metadata)
                        checkpoint("headers_validated")
                        left = metadata["length"]
                        while left:
                            remaining(); amount = min(1 << 20, left); read_error = None
                            try: chunk = response.read(amount)
                            except IncompleteRead as error: chunk, read_error = error.partial, error
                            count(chunk, amount)
                            if chunk: write_all(target, chunk); left -= len(chunk)
                            if read_error:
                                sync_body(target); raise read_error
                            if not chunk: raise EOFError("range body ended before promised length")
                        remaining(); read_error = None
                        try: extra = response.read(1)
                        except IncompleteRead as error: extra, read_error = error.partial, error
                        count(extra, 1)
                        if extra:
                            result["unexpected_bytes"] += len(extra)
                            surplus = evidence_dir / f"unexpected{index:04d}.bin"
                            extra_fd = os.open(surplus, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                            with os.fdopen(extra_fd, "wb") as handle:
                                handle.write(extra); handle.flush(); os.fsync(handle.fileno())
                            raise ValueError("range returned surplus body byte; operation terminal")
                        if read_error: raise read_error
                    sync_body(target)
                    durable_json(evidence_dir, f"response{index:04d}.json", dict(index=index, complete=True,
                                 retained_bytes=result["retained_bytes"], application_returned_bytes=result["application_returned_bytes"], sha256=digest.hexdigest()))
                    pending = None; checkpoint("segment_committed")
                result["complete"] = result["transport_complete"] = True
                checkpoint("transport_complete_not_archive_admission")
    except urllib.error.HTTPError as error:
        result["complete"] = result["transport_complete"] = False
        result["failure"] = "HTTPError: " + str(error) + "; body unread"
        error.close()
    except Exception as error:
        result["complete"] = result["transport_complete"] = False
        result["failure"] = type(error).__name__ + ": " + str(error)
    result["elapsed_seconds"] = clock() - started
    result["retained_size_after_close"] = destination.stat().st_size if destination.exists() else 0
    result["bookkeeping_consistent"] = result["retained_size_after_close"] == result["retained_bytes"]
    result["durable_prefix_bytes"], result["durable_prefix_sha256"] = durable
    result["durable_prefix_valid_for_observed_file"] = result["retained_size_after_close"] >= durable[0]
    if result["transport_complete"] and (not result["bookkeeping_consistent"] or durable[0] != result["retained_bytes"]):
        result["complete"] = result["transport_complete"] = False
        result["failure"] = "post-close body/durable accounting mismatch"
    result["sha256"] = digest.hexdigest() if result["retained_size_after_close"] == result["retained_bytes"] else None
    result["application_byte_count_complete"] = result["bookkeeping_consistent"] and not result.get("failure", "").startswith("TimeoutError")
    result["returned_sha256"] = returned_digest.hexdigest() if result["application_byte_count_complete"] else None
    result["possible_unaccounted_returned_bytes_upper_bound"] = 0 if result["application_byte_count_complete"] else 1 << 20
    result["pending_request"] = pending
    result["uncertain_retained_suffix_bytes"] = max(0, result["retained_size_after_close"] - durable[0])
    if not result["transport_complete"]:
        try: checkpoint("terminal_incomplete_no_automatic_restart")
        except Exception as error: result["checkpoint_failure"] = type(error).__name__ + ": " + str(error)
    durable_json(evidence_dir, "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args()
    authorization = json.loads(args.authorization.read_text())
    establish_resources(); gate = resource_gate()
    result = acquire_ranges(args.destination, args.evidence_dir, authorization)
    print(json.dumps(dict(complete=result["transport_complete"], requests=result["requests_consumed"],
                          bytes=result["application_returned_bytes"], resource_prelaunch=gate)))
    raise SystemExit(0 if result["transport_complete"] else 1)


if __name__ == "__main__":
    main()
