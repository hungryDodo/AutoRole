"""Prepared, owner-authorized full-archive acquisition; never open a member."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data.audit_sensorscope_metadata import establish_resources, resource_gate

URL = "https://archive.ics.uci.edu/static/public/251/gas+sensor+arrays+in+open+sampling+settings.zip"
CAP = 8 << 30
MIN_FREE = 9 << 30
WALL_SECONDS = 7200


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def canonical_open(request, timeout):
    return urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout)


@contextmanager
def operation_deadline(seconds):
    previous = signal.getsignal(signal.SIGALRM)
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise ValueError("another operation already owns the deadline timer")
    def expired(signum, frame):
        raise TimeoutError("whole-operation transfer/catalogue deadline")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def acquire(destination: Path, authorization: dict, *, opener=canonical_open,
            disk_usage=shutil.disk_usage, clock=time.monotonic,
            socket_timeout_seconds=20) -> dict:
    """One stream only, conditional on a separately recorded owner reply."""
    if (authorization.get("source") != "explicit_owner_reply"
            or authorization.get("scope") not in (
                "uci251_full_archive_8GiB_7200s",
                "uci251_one_recovery_8GiB_7200s_after_terminal_timeout")
            or not authorization.get("quoted_reply")):
        raise ValueError("explicit owner resource authorization is required")
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError("destination must be a new file in an existing directory")
    resolved = destination.resolve()
    if resolved.is_relative_to(ROOT):
        ignored = subprocess.run(["git", "check-ignore", "--quiet", "--no-index", "--",
                                  str(resolved.relative_to(ROOT))], cwd=ROOT).returncode == 0
        if not ignored:
            raise ValueError("repository archive destination must be ignored by Git")
    if disk_usage(destination.parent).free < MIN_FREE:
        raise ValueError("destination needs at least 9 GiB free; no cleanup is automatic")
    if (isinstance(socket_timeout_seconds, bool)
            or not isinstance(socket_timeout_seconds, (int, float))
            or not 1 <= socket_timeout_seconds <= 300):
        raise ValueError("socket timeout must be finite within1to300seconds")
    result = {"complete": False, "url": URL, "received_bytes": 0, "retained_bytes": 0,
              "member_bodies_opened": 0, "attempts": 1, "authorization": authorization,
              "numeric_work_launched": False}
    result["socket_timeout_seconds"] = socket_timeout_seconds
    digest = hashlib.sha256()
    received_digest = hashlib.sha256()
    started = clock()
    try:
        with operation_deadline(WALL_SECONDS):
            request = urllib.request.Request(URL, headers={"Accept-Encoding": "identity"})
            with opener(request, timeout=socket_timeout_seconds) as response:
                result.update(status=response.status, headers=dict(response.headers), final_url=response.url)
                if (response.status != 200 or response.url != URL
                        or response.headers.get("Content-Encoding") not in (None, "", "identity")):
                    raise ValueError("unexpected archive response before body read")
                length = response.headers.get("Content-Length")
                if length is not None and not 0 < int(length) <= CAP:
                    raise ValueError("archive Content-Length exceeds authorized cap")
                fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb", buffering=0) as target:
                    while True:
                        if length is not None and result["received_bytes"] == int(length):
                            break
                        if result["received_bytes"] == CAP:
                            raise ValueError("authorized cap reached without a known complete length")
                        read_error = None
                        try:
                            chunk = response.read(min(1 << 20, CAP - result["received_bytes"]))
                        except IncompleteRead as error:
                            chunk, read_error = error.partial, error
                        if not chunk:
                            if read_error:
                                raise read_error
                            break
                        first = result["received_bytes"] == 0
                        received_digest.update(chunk)
                        result["received_bytes"] += len(chunk)
                        remaining = memoryview(chunk)
                        while remaining:
                            count = target.write(remaining)
                            if not count:
                                raise OSError("short write without progress")
                            digest.update(remaining[:count])
                            result["retained_bytes"] += count
                            remaining = remaining[count:]
                        if first and not chunk.startswith(b"PK\x03\x04"):
                            raise ValueError("response is not a ZIP local header")
                        if read_error:
                            raise read_error
                    os.fsync(target.fileno())
                if length is not None and result["received_bytes"] != int(length):
                    raise ValueError("truncated archive body")
            # Catalogue only; never inflate a sensor member.
            with zipfile.ZipFile(destination) as archive:
                members = archive.infolist()
                result["catalogue_entries"] = len(members)
                result["catalogue_names_sha256"] = hashlib.sha256(
                    "\n".join(info.filename for info in members).encode()).hexdigest()
            result["complete"] = True
    except urllib.error.HTTPError as error:
        result.update(status=error.code, headers=dict(error.headers),
                      failure="HTTPError: " + str(error) + "; body unread")
        error.close()
    except Exception as error:
        result["failure"] = type(error).__name__ + ": " + str(error)
    actual_size = destination.stat().st_size if destination.exists() else 0
    result.update(sha256=digest.hexdigest() if actual_size == result["retained_bytes"] else None,
                  received_sha256=received_digest.hexdigest(), retained_size_after_close=actual_size,
                  elapsed_seconds=clock() - started, archive_path=str(destination),
                  retained_private=True, ignored_or_outside_repository=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if args.result.exists():
        raise ValueError("result already exists")
    # Reserve and durably mark evidence before any request.  A missing result
    # directory therefore cannot strand a completed transfer without a record.
    with args.result.open("x") as handle:
        json.dump({"status": "prelaunch_no_network_yet", "destination": str(args.destination)}, handle)
        handle.flush()
        os.fsync(handle.fileno())
        try:
            authorization = json.loads(args.authorization.read_text())
            establish_resources()
            gate = resource_gate()
            result = acquire(args.destination, authorization)
            result["resource_prelaunch"] = gate
        except Exception as error:
            result = {"complete": False, "failure": type(error).__name__ + ": " + str(error)}
        handle.seek(0)
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
