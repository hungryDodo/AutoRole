"""Descriptor-bound raw source access for the N1 prepared-v2 child.

The public preparation entry point supplies the code-owned roster.  This module
keeps each verified file descriptor open from hashing through parsing, rejects
symlinks in every roster path component, and detects replacement of either the
configured root or a named source before evidence can be returned.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import ctypes
from dataclasses import asdict, dataclass
import errno
import gzip
from hashlib import sha256
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, BinaryIO, Final


_HEX: Final = frozenset("0123456789abcdef")
DEFAULT_MAX_LINE_BYTES: Final[int] = 1 << 20
HASH_CHUNK_BYTES: Final[int] = 1 << 20
MAX_RESIDENT_PAYLOAD_BYTES: Final[int] = 64 * 1024 * 1024
RENAME_NOREPLACE: Final[int] = 1


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or set(value) - _HEX:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _relative_parts(relative_path: object) -> tuple[str, ...]:
    if not isinstance(relative_path, str) or not relative_path or "\x00" in relative_path:
        raise ValueError("raw relative path must be non-empty NUL-free text")
    path = PurePosixPath(relative_path)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("raw relative path must stay below its configured root")
    if str(path) != relative_path:
        raise ValueError("raw relative path must use canonical POSIX spelling")
    return tuple(path.parts)


def _open_root(root: Path) -> int:
    if not root.is_absolute():
        raise ValueError("raw source root must be absolute")
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(root, flags)
    except OSError as error:
        raise ValueError("raw source root must be an existing non-symlink directory") from error
    if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError("raw source root must be a directory")
    return descriptor


def _open_below(root_fd: int, parts: Sequence[str]) -> int:
    current = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            following = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = following
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(parts[-1], flags, dir_fd=current)
    except OSError as error:
        raise ValueError("raw roster path is missing, symlinked, or not readable") from error
    finally:
        os.close(current)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise ValueError("raw roster member must be a regular file")
    return descriptor


def _hash_fd(descriptor: int) -> tuple[str, int]:
    digest = sha256()
    size = os.fstat(descriptor).st_size
    offset = 0
    while offset < size:
        chunk = os.pread(descriptor, min(HASH_CHUNK_BYTES, size - offset), offset)
        if not chunk:
            raise ValueError("raw source truncated while hashing")
        digest.update(chunk)
        offset += len(chunk)
    if os.fstat(descriptor).st_size != size:
        raise ValueError("raw source size changed while hashing")
    return digest.hexdigest(), size


@dataclass(frozen=True)
class SourceIdentity:
    relative_path: str
    expected_sha256: str
    actual_sha256: str
    size_bytes: int
    device: int
    inode: int
    regular_nofollow: bool = True


@dataclass(frozen=True)
class RawLine:
    row_id: str
    line_number: int
    offset: int
    data: bytes
    sha256: str


class BoundRawSource:
    """One hash-verified regular source held by descriptor until parsing ends."""

    def __init__(
        self,
        root: Path,
        relative_path: str,
        expected_sha256: str,
        *,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    ) -> None:
        if type(max_line_bytes) is not int or max_line_bytes <= 0 or max_line_bytes > MAX_RESIDENT_PAYLOAD_BYTES:
            raise ValueError("maximum line size must be within the 64 MiB payload bound")
        self.root = root
        self.relative_path = relative_path
        self._parts = _relative_parts(relative_path)
        self._root_fd = _open_root(root)
        self._root_stat = os.fstat(self._root_fd)
        try:
            self._fd = _open_below(self._root_fd, self._parts)
            actual, size = _hash_fd(self._fd)
            expected = _sha(expected_sha256, "raw source SHA-256")
            if actual != expected:
                raise ValueError(f"raw source hash mismatch for {relative_path}")
            source_stat = os.fstat(self._fd)
            self.identity = SourceIdentity(
                relative_path, expected, actual, size, source_stat.st_dev, source_stat.st_ino,
            )
            self.max_line_bytes = max_line_bytes
            self._closed = False
            self.verify_named_identity()
        except BaseException:
            if hasattr(self, "_fd"):
                os.close(self._fd)
            os.close(self._root_fd)
            raise

    @property
    def descriptor(self) -> int:
        if self._closed:
            raise ValueError("raw source descriptor is closed")
        return self._fd

    def verify_named_identity(self) -> None:
        """Reopen the canonical name without following links and compare inodes."""

        if self._closed:
            raise ValueError("raw source descriptor is closed")
        reopened_root = _open_root(self.root)
        try:
            current_root = os.fstat(reopened_root)
            if (current_root.st_dev, current_root.st_ino) != (
                self._root_stat.st_dev,
                self._root_stat.st_ino,
            ):
                raise ValueError("configured raw source root identity changed")
            reopened = _open_below(reopened_root, self._parts)
            try:
                current = os.fstat(reopened)
                held = os.fstat(self._fd)
                if (current.st_dev, current.st_ino, current.st_size) != (
                    held.st_dev,
                    held.st_ino,
                    held.st_size,
                ):
                    raise ValueError("named raw source identity changed")
                actual, size = _hash_fd(self._fd)
                if actual != self.identity.expected_sha256 or size != self.identity.size_bytes:
                    raise ValueError("held raw source content identity changed")
            finally:
                os.close(reopened)
        finally:
            os.close(reopened_root)

    def _row_id(self, offset: int, length: int, digest: str) -> str:
        source_tag = sha256(self.relative_path.encode("utf-8")).hexdigest()[:16]
        return f"n1row-v1:{source_tag}:{offset}:{length}:{digest}"

    def iter_lines(self) -> Iterable[RawLine]:
        """Yield complete physical lines while bounding the largest resident line."""

        self.verify_named_identity()
        duplicate = os.dup(self.descriptor)
        os.lseek(duplicate, 0, os.SEEK_SET)
        offset = 0
        line_number = 0
        try:
            with os.fdopen(duplicate, "rb", buffering=HASH_CHUNK_BYTES) as stream:
                while True:
                    data = stream.readline(self.max_line_bytes + 1)
                    if not data:
                        break
                    line_number += 1
                    if len(data) > self.max_line_bytes:
                        raise ValueError("raw source line exceeds the bounded reader limit")
                    if not data.endswith(b"\n"):
                        raise ValueError("raw source is truncated or lacks a final record newline")
                    if b"\x00" in data:
                        raise ValueError("raw source line contains NUL")
                    digest = sha256(data).hexdigest()
                    yield RawLine(
                        self._row_id(offset, len(data), digest), line_number, offset, data, digest,
                    )
                    offset += len(data)
        except BaseException:
            # fdopen owns the duplicate only after successful construction.
            try:
                os.close(duplicate)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise
            raise
        if offset != self.identity.size_bytes:
            raise ValueError("raw source byte coverage changed during line iteration")
        self.verify_named_identity()

    def read_row(self, row_id: str) -> bytes:
        """Read one exact previously indexed line without trusting caller offsets."""

        if not isinstance(row_id, str):
            raise ValueError("raw row ID must be text")
        parts = row_id.split(":")
        source_tag = sha256(self.relative_path.encode("utf-8")).hexdigest()[:16]
        if len(parts) != 5 or parts[:2] != ["n1row-v1", source_tag]:
            raise ValueError("raw row ID is not bound to this source")
        try:
            offset, length = int(parts[2]), int(parts[3])
        except ValueError as error:
            raise ValueError("raw row ID offsets are malformed") from error
        digest = _sha(parts[4], "raw row SHA-256")
        if offset < 0 or length <= 0 or length > self.max_line_bytes:
            raise ValueError("raw row ID range is outside the bounded reader")
        data = os.pread(self.descriptor, length, offset)
        if len(data) != length or not data.endswith(b"\n") or sha256(data).hexdigest() != digest:
            raise ValueError("raw row bytes no longer match their indexed identity")
        return data

    def duplicate_stream(self) -> BinaryIO:
        """Return a caller-owned descriptor stream for bounded decompression checks."""

        duplicate = os.dup(self.descriptor)
        os.lseek(duplicate, 0, os.SEEK_SET)
        return os.fdopen(duplicate, "rb", buffering=HASH_CHUNK_BYTES)

    def close(self, *, verify: bool = True) -> None:
        if self._closed:
            return
        try:
            if verify:
                self.verify_named_identity()
        finally:
            os.close(self._fd)
            os.close(self._root_fd)
            self._closed = True

    def __enter__(self) -> BoundRawSource:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close(verify=exc_type is None)


class BoundRawRoster:
    """Exact multi-file source roster with all members held open together."""

    def __init__(self, root: Path, entries: Sequence[Mapping[str, Any]]) -> None:
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
            raise ValueError("raw source roster must be a non-empty sequence")
        self.root = root
        self.sources: dict[str, BoundRawSource] = {}
        try:
            for entry in entries:
                if not isinstance(entry, Mapping) or set(entry) != {"relative_path", "sha256"}:
                    raise ValueError("raw source roster entries have an unexpected schema")
                relative = entry["relative_path"]
                if not isinstance(relative, str) or relative in self.sources:
                    raise ValueError("raw source roster paths must be unique text")
                self.sources[relative] = BoundRawSource(root, relative, entry["sha256"])
        except BaseException:
            self.close(verify=False)
            raise

    def __getitem__(self, relative_path: str) -> BoundRawSource:
        try:
            return self.sources[relative_path]
        except KeyError as error:
            raise ValueError("raw source is not in the frozen roster") from error

    def identity_manifest(self) -> list[dict[str, Any]]:
        return [asdict(source.identity) for source in self.sources.values()]

    def verify(self) -> None:
        for source in self.sources.values():
            source.verify_named_identity()

    def close(self, *, verify: bool = True) -> None:
        first_error: BaseException | None = None
        for source in self.sources.values():
            try:
                source.close(verify=verify)
            except BaseException as error:
                first_error = first_error or error
        if first_error is not None:
            raise first_error

    def __enter__(self) -> BoundRawRoster:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close(verify=exc_type is None)


def validate_gzip_mirror(compressed: BoundRawSource, plain: BoundRawSource) -> dict[str, Any]:
    """Stream a gzip member and bind its uncompressed bytes to the pinned plain file."""

    digest = sha256()
    count = 0
    try:
        with compressed.duplicate_stream() as raw, gzip.GzipFile(fileobj=raw, mode="rb") as archive:
            while True:
                chunk = archive.read(HASH_CHUNK_BYTES)
                if not chunk:
                    break
                digest.update(chunk)
                count += len(chunk)
    except (OSError, EOFError) as error:
        raise ValueError("Intel gzip source is truncated or malformed") from error
    if digest.hexdigest() != plain.identity.actual_sha256 or count != plain.identity.size_bytes:
        raise ValueError("Intel gzip member does not reproduce the pinned data.txt bytes")
    compressed.verify_named_identity()
    plain.verify_named_identity()
    return {
        "schema": "autorole.n1.gzip-mirror.v1",
        "compressed_sha256": compressed.identity.actual_sha256,
        "uncompressed_sha256": digest.hexdigest(),
        "uncompressed_size_bytes": count,
        "stream_chunk_bytes": HASH_CHUNK_BYTES,
        "maximum_resident_payload_bytes": MAX_RESIDENT_PAYLOAD_BYTES,
    }


def _open_parent(parent: Path) -> tuple[int, os.stat_result]:
    if not parent.is_absolute():
        raise ValueError("publication parent must be absolute")
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(parent, flags)
    except OSError as error:
        raise ValueError("publication parent must be an existing non-symlink directory") from error
    return descriptor, os.fstat(descriptor)


def _verify_parent(parent: Path, held: os.stat_result) -> None:
    descriptor, current = _open_parent(parent); os.close(descriptor)
    if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino):
        raise ValueError("named publication parent identity changed")


def _open_file_below(root_fd: int, parts: Sequence[str]) -> int:
    current = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            following = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=current,
            )
            os.close(current); current = following
        descriptor = os.open(parts[-1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=current)
    except BaseException:
        os.close(current); raise
    os.close(current)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor); raise ValueError("publication member must be a regular file")
    return descriptor


def _lstat_below(root_fd: int, parts: Sequence[str]) -> os.stat_result:
    current = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            following = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=current,
            )
            os.close(current); current = following
        return os.stat(parts[-1], dir_fd=current, follow_symlinks=False)
    finally:
        os.close(current)


def _tree_paths(root_fd: int, prefix: tuple[str, ...] = ()) -> set[str]:
    result: set[str] = set()
    for entry in os.scandir(root_fd):
        parts = prefix + (entry.name,)
        if entry.is_symlink():
            raise ValueError("publication tree cannot contain a symlink")
        if entry.is_dir(follow_symlinks=False):
            child = os.open(
                entry.name, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=root_fd,
            )
            try:
                result.update(_tree_paths(child, parts))
            finally:
                os.close(child)
        elif entry.is_file(follow_symlinks=False):
            result.add("/".join(parts))
        else:
            raise ValueError("publication member must be regular")
    return result


def _verify_bound_tree(
    root_fd: int,
    root_binding: tuple[int, int, int, int],
    file_bindings: Mapping[str, tuple[int, int, int, int, int]],
) -> None:
    root = os.fstat(root_fd)
    if (root.st_dev, root.st_ino, root.st_ctime_ns, stat.S_IMODE(root.st_mode)) != root_binding:
        raise ValueError("publication root differs from its external receipt binding")
    if _tree_paths(root_fd) != set(file_bindings):
        raise ValueError("publication tree differs from its external receipt")
    inodes: set[tuple[int, int]] = set()
    for path, expected in file_bindings.items():
        info = _lstat_below(root_fd, _relative_parts(path)); identity = (info.st_dev, info.st_ino)
        actual = (info.st_dev, info.st_ino, info.st_size, stat.S_IMODE(info.st_mode), info.st_ctime_ns)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or identity in inodes or actual != expected:
            raise ValueError("published file identity changed from external receipt binding")
        inodes.add(identity)


def _write_tree(parent_fd: int, stage: str, files: Mapping[str, bytes]) -> None:
    stage_fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
    try:
        made: set[tuple[str, ...]] = set()
        for relative, data in sorted(files.items()):
            parts = _relative_parts(relative); current = os.dup(stage_fd)
            try:
                prefix: tuple[str, ...] = ()
                for part in parts[:-1]:
                    prefix += (part,)
                    if prefix not in made:
                        try:
                            os.mkdir(part, 0o700, dir_fd=current)
                        except FileExistsError:
                            pass
                        made.add(prefix)
                    following = os.open(
                        part, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=current,
                    )
                    os.close(current); current = following
                descriptor = os.open(
                    parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                    0o600, dir_fd=current,
                )
                try:
                    view = memoryview(data)
                    while view:
                        written = os.write(descriptor, view)
                        if written <= 0:
                            raise OSError("short publication write")
                        view = view[written:]
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                os.fsync(current)
            finally:
                os.close(current)
        os.fsync(stage_fd)
    finally:
        os.close(stage_fd)


def _validate_staged_tree(
    parent_fd: int, stage: str, files: Mapping[str, bytes],
) -> dict[str, tuple[os.stat_result, str]]:
    stage_fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
    try:
        if _tree_paths(stage_fd) != set(files):
            raise ValueError("staged publication tree differs from its exact file roster")
        inodes: set[tuple[int, int]] = set()
        verified: dict[str, tuple[os.stat_result, str]] = {}
        for relative, expected in files.items():
            descriptor = _open_file_below(stage_fd, _relative_parts(relative))
            try:
                info = os.fstat(descriptor); identity = (info.st_dev, info.st_ino)
                if info.st_nlink != 1 or identity in inodes:
                    raise ValueError("staged publication files must not alias through hardlinks")
                inodes.add(identity)
                digest = sha256(); count = 0
                while chunk := os.read(descriptor, HASH_CHUNK_BYTES):
                    digest.update(chunk); count += len(chunk)
                after = os.fstat(descriptor)
            finally:
                os.close(descriptor)
            before_binding = (
                info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
                info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            )
            after_binding = (
                after.st_dev, after.st_ino, after.st_mode, after.st_nlink,
                after.st_size, after.st_mtime_ns, after.st_ctime_ns,
            )
            if before_binding != after_binding or count != len(expected) or digest.hexdigest() != sha256(expected).hexdigest():
                raise ValueError("staged publication bytes changed before atomic publish")
            verified[relative] = (info, digest.hexdigest())
        return verified
    finally:
        os.close(stage_fd)


def _lock_tree(root_fd: int) -> None:
    for entry in os.scandir(root_fd):
        if entry.is_dir(follow_symlinks=False):
            child = os.open(
                entry.name, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=root_fd,
            )
            try:
                _lock_tree(child); os.fchmod(child, 0o500)
            finally:
                os.close(child)
        elif entry.is_file(follow_symlinks=False):
            descriptor = os.open(entry.name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=root_fd)
            try:
                os.fchmod(descriptor, 0o400); os.fsync(descriptor)
            finally:
                os.close(descriptor)
        else:
            raise ValueError("publication tree cannot be locked safely")
    os.fsync(root_fd)


def _remove_tree(parent_fd: int, name: str) -> None:
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
    except FileNotFoundError:
        return
    try:
        os.fchmod(descriptor, 0o700)
        for entry in os.scandir(descriptor):
            if entry.is_dir(follow_symlinks=False):
                _remove_tree(descriptor, entry.name)
            else:
                os.unlink(entry.name, dir_fd=descriptor)
    finally:
        os.close(descriptor)
    os.rmdir(name, dir_fd=parent_fd)


def _rename_noreplace(parent_fd: int, source: str, destination: str) -> None:
    renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if renameat2 is None:
        raise RuntimeError("atomic RENAME_NOREPLACE is unavailable on this platform")
    result = renameat2(
        ctypes.c_int(parent_fd), ctypes.c_char_p(os.fsencode(source)),
        ctypes.c_int(parent_fd), ctypes.c_char_p(os.fsencode(destination)), ctypes.c_uint(RENAME_NOREPLACE),
    )
    if result != 0:
        error = ctypes.get_errno()
        if error in {17, 39}:
            raise FileExistsError("prepared-v2 destination already exists")
        raise OSError(error, os.strerror(error))


__all__ = [
    "BoundRawRoster",
    "BoundRawSource",
    "DEFAULT_MAX_LINE_BYTES",
    "HASH_CHUNK_BYTES",
    "MAX_RESIDENT_PAYLOAD_BYTES",
    "RawLine",
    "SourceIdentity",
    "_lock_tree", "_lstat_below", "_open_file_below", "_open_parent", "_remove_tree",
    "_rename_noreplace", "_tree_paths", "_validate_staged_tree", "_verify_bound_tree",
    "_verify_parent", "_write_tree",
    "validate_gzip_mirror",
]
