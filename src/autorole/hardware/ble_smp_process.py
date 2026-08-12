"""Bounded file/process primitives for read-only BLE attestation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import selectors
import signal
import stat
import subprocess
import time
from typing import Callable, Iterator


class ProcessBoundaryError(ValueError):
    def __init__(self, message: str, *, code: str):
        super().__init__(message)
        self.code = code


def read_bounded_regular(
    path: str | Path, *, label: str, max_bytes: int
) -> tuple[Path, bytes]:
    """Read at most ``max_bytes + 1`` from one no-follow regular-file FD."""

    candidate = Path(path)
    descriptor: int | None = None
    try:
        descriptor = os.open(
            candidate,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ProcessBoundaryError(
                f"{label} must be a single-link regular file", code="not_regular"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            data = stream.read(max_bytes + 1)
    except ProcessBoundaryError:
        raise
    except OSError as exc:
        raise ProcessBoundaryError(f"{label} is unavailable", code="unavailable") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if len(data) > max_bytes:
        raise ProcessBoundaryError(
            f"{label} exceeds the {max_bytes}-byte read limit", code="oversize"
        )
    return candidate.resolve(), data


@dataclass(frozen=True)
class ToolSnapshot:
    device: int
    inode: int
    size: int
    mode: int
    links: int
    sha256: str

    def evidence(self) -> dict[str, int | str]:
        return {
            "stat_device": self.device,
            "stat_inode": self.inode,
            "size_bytes": self.size,
            "mode": self.mode,
            "link_count": self.links,
            "sha256": self.sha256,
        }


def _hash_descriptor(descriptor: int) -> str:
    os.lseek(descriptor, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
    os.lseek(descriptor, 0, os.SEEK_SET)
    return digest.hexdigest()


def _snapshot_descriptor(
    descriptor: int, *, require_single_link: bool = True
) -> ToolSnapshot:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or (require_single_link and info.st_nlink != 1):
        raise ProcessBoundaryError(
            "tool must be a single-link regular file", code="tool_not_regular"
        )
    if info.st_mode & 0o111 == 0:
        raise ProcessBoundaryError("tool is not executable", code="tool_not_executable")
    return ToolSnapshot(
        device=info.st_dev,
        inode=info.st_ino,
        size=info.st_size,
        mode=stat.S_IMODE(info.st_mode),
        links=info.st_nlink,
        sha256=_hash_descriptor(descriptor),
    )


@dataclass
class BoundExecutable:
    path: Path
    descriptor: int
    pre: ToolSnapshot

    @property
    def proc_path(self) -> str:
        path = f"/proc/self/fd/{self.descriptor}"
        if not Path(path).exists():
            raise ProcessBoundaryError(
                "descriptor execution path is unavailable", code="proc_fd_unavailable"
            )
        return path

    def verify_after(self) -> ToolSnapshot:
        post_descriptor = _snapshot_descriptor(
            self.descriptor, require_single_link=False
        )
        if post_descriptor != self.pre:
            raise ProcessBoundaryError(
                "bound tool descriptor changed during execution", code="tool_fd_changed"
            )
        with open_bound_executable(self.path, self.pre.sha256) as rebound:
            post_path = rebound.pre
        if post_path != self.pre:
            raise ProcessBoundaryError(
                "tool path identity changed during execution", code="tool_path_changed"
            )
        return post_descriptor


@contextmanager
def open_bound_executable(
    path: str | Path, expected_sha256: str
) -> Iterator[BoundExecutable]:
    candidate = Path(path)
    descriptor: int | None = None
    try:
        descriptor = os.open(
            candidate,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        snapshot = _snapshot_descriptor(descriptor)
        if snapshot.sha256 != expected_sha256:
            raise ProcessBoundaryError("tool SHA-256 mismatch", code="tool_sha256_mismatch")
        yield BoundExecutable(candidate, descriptor, snapshot)
    except ProcessBoundaryError:
        raise
    except OSError as exc:
        raise ProcessBoundaryError("tool is unavailable", code="tool_missing") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def inspect_executable(
    path: str | Path, expected_sha256: str
) -> tuple[str | None, ToolSnapshot | None]:
    try:
        with open_bound_executable(path, expected_sha256) as executable:
            return None, executable.pre
    except ProcessBoundaryError as exc:
        return exc.code, None


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        pass


PopenFactory = Callable[..., subprocess.Popen[bytes]]


@dataclass(frozen=True)
class BoundedExecution:
    stdout: bytes
    pre_tool: ToolSnapshot
    post_tool: ToolSnapshot
    descriptor_executed: bool


def run_bound_json_tool(
    executable: BoundExecutable,
    arguments: list[str],
    *,
    timeout_seconds: int,
    max_stdout_bytes: int,
    popen_factory: PopenFactory | None = None,
) -> BoundedExecution:
    """Execute the hashed FD and drain stdout with an in-loop hard byte bound."""

    factory = popen_factory or subprocess.Popen
    command = [executable.proc_path, *arguments]
    try:
        process = factory(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
            env={"LANG": "C", "PATH": "/usr/bin:/bin"},
            pass_fds=(executable.descriptor,),
            start_new_session=True,
        )
    except OSError as exc:
        raise ProcessBoundaryError(
            "read-only attestation tool failed to start", code="tool_start_failed"
        ) from exc
    if process.stdout is None:
        _terminate(process)
        raise ProcessBoundaryError("tool stdout pipe is absent", code="stdout_absent")
    deadline = time.monotonic() + timeout_seconds
    output = bytearray()
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProcessBoundaryError(
                    "read-only BLE SMP attestation timed out", code="timeout"
                )
            if not selector.select(remaining):
                raise ProcessBoundaryError(
                    "read-only BLE SMP attestation timed out", code="timeout"
                )
            allowance = max_stdout_bytes + 1 - len(output)
            chunk = os.read(process.stdout.fileno(), min(8192, allowance))
            if not chunk:
                break
            output.extend(chunk)
            if len(output) > max_stdout_bytes:
                raise ProcessBoundaryError(
                    "attestation response exceeds bounded stdout limit", code="stdout_oversize"
                )
        remaining = max(0.001, deadline - time.monotonic())
        returncode = process.wait(timeout=remaining)
        if returncode != 0:
            raise ProcessBoundaryError(
                "read-only attestation tool returned failure", code="tool_failed"
            )
        post = executable.verify_after()
        return BoundedExecution(bytes(output), executable.pre, post, True)
    except subprocess.TimeoutExpired as exc:
        raise ProcessBoundaryError(
            "read-only BLE SMP attestation timed out", code="timeout"
        ) from exc
    finally:
        selector.close()
        _terminate(process)


__all__ = [
    "BoundedExecution",
    "PopenFactory",
    "ProcessBoundaryError",
    "ToolSnapshot",
    "inspect_executable",
    "open_bound_executable",
    "read_bounded_regular",
    "run_bound_json_tool",
]
