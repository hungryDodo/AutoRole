"""Small, deterministic provenance records for generated experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Iterable


def safe_ignored_output(path: Path, output_root: Path, repository_root: Path) -> Path:
    resolved = path.resolve(strict=False)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", str(path)], cwd=repository_root, check=False,
    ).returncode == 0
    if resolved.parent != output_root.resolve() or path.exists() or path.is_symlink() or not ignored:
        raise FileExistsError(f"unsafe, tracked, or existing output: {path}")
    return resolved


def repository_state(root: str | Path) -> tuple[str, str]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout
    return head, status


def repository_state_lines(root: str | Path) -> tuple[str, tuple[str, ...]]:
    """Preserve legacy runner snapshots, including check_output failure semantics."""
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True,
    ).strip()
    status = tuple(subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=root, text=True,
    ).splitlines())
    return head, status


def committed_bytes(path: Path, root: Path, head: str) -> bytes:
    """Read an input only if its working bytes match the retained launch commit."""
    resolved = path.resolve()
    relative = resolved.relative_to(root)
    raw = resolved.read_bytes()
    committed = subprocess.check_output(
        ["git", "show", f"{head}:{relative.as_posix()}"], cwd=root,
    )
    if raw != committed:
        raise RuntimeError(f"{relative} differs from the launch commit")
    return raw


def repository_state_paths(root: str | Path) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Keep tracked status lines and sorted untracked paths in the legacy format."""
    head, status = repository_state(root)
    lines = status.splitlines()
    tracked = tuple(line for line in lines if not line.startswith("?? "))
    untracked = tuple(sorted(line[3:] for line in lines if line.startswith("?? ")))
    return head, tracked, untracked


def strict_json_object(raw: bytes, label: str) -> dict[str, object]:
    """Parse retained objects with the legacy duplicate/constant rejection rules."""
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in items:
            if key in value:
                raise ValueError(f"duplicate JSON key in {label}: {key}")
            value[key] = item
        return value

    parsed = json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} is not a JSON object")
    return parsed


def write_exclusive_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_exclusive_json_preserialized(path: Path, value: object) -> None:
    """Write the historical pre-serialized, exclusive JSON format without fsync."""
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_evidence(
    path: str | Path,
    *,
    purpose: str | None = None,
    reproducible: bool | None = None,
) -> dict[str, object]:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    record: dict[str, object] = {
        "path": str(source),
        "size_bytes": source.stat().st_size,
        "sha256": sha256_path(source),
    }
    if purpose is not None:
        record["purpose"] = purpose
    if reproducible is not None:
        record["reproducible"] = bool(reproducible)
    return record


def verify_file_evidence(record: object) -> Path:
    if not isinstance(record, dict):
        raise ValueError("file evidence must be a JSON object")
    path = Path(str(record.get("path", "")))
    expected_size = record.get("size_bytes")
    expected_sha = record.get("sha256")
    if not path.is_file():
        raise ValueError(f"evidence file is missing: {path}")
    if not isinstance(expected_size, int) or isinstance(expected_size, bool):
        raise ValueError("file evidence has an invalid size")
    if path.stat().st_size != expected_size:
        raise ValueError(f"evidence file size changed: {path}")
    if not isinstance(expected_sha, str) or sha256_path(path) != expected_sha:
        raise ValueError(f"evidence file SHA-256 changed: {path}")
    return path


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def generator_provenance(root: str | Path, script: str | Path) -> dict[str, object]:
    repository = Path(root).resolve()
    status = _git(repository, "status", "--porcelain", "--untracked-files=all")
    return {
        "schema": "autorole.generator-provenance-v1",
        "git_commit": _git(repository, "rev-parse", "HEAD"),
        "git_dirty": bool(status),
        "script": file_evidence(script, purpose="report_generator"),
    }


def source_snapshot(root: str | Path, paths: Iterable[str | Path]) -> dict[str, object]:
    """Hash an explicit build-relevant source set, including relative file names."""

    repository = Path(root).resolve()
    files: set[Path] = set()
    for item in paths:
        path = (repository / item).resolve()
        if repository not in path.parents and path != repository:
            raise ValueError(f"source path escapes repository: {path}")
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files.update(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file()
                and "__pycache__" not in candidate.parts
                and "generated" not in candidate.relative_to(repository).parts
            )
        else:
            raise FileNotFoundError(path)
    entries = []
    for path in sorted(files, key=lambda value: value.relative_to(repository).as_posix()):
        entries.append(
            {
                "path": path.relative_to(repository).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_path(path),
            }
        )
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": "autorole.source-snapshot-v1",
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "file_count": len(entries),
        "files": entries,
    }


def _command_output(command: list[str]) -> str | None:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return None
    return (result.stdout or result.stderr).strip()


def _registered_sdk_root() -> Path | None:
    configured = os.environ.get("ZEPHYR_SDK_INSTALL_DIR")
    if configured and Path(configured).is_dir():
        return Path(configured).resolve()
    registry = Path.home() / ".cmake" / "packages" / "Zephyr-sdk"
    if not registry.is_dir():
        return None
    roots = []
    for entry in registry.iterdir():
        if not entry.is_file():
            continue
        candidate = Path(entry.read_text(encoding="utf-8").strip()).parent
        if (candidate / "sdk_version").is_file():
            roots.append(candidate.resolve())
    return sorted(set(roots))[-1] if roots else None


def zephyr_build_environment(zephyr_base: str | Path) -> dict[str, object]:
    """Capture the source modules and compiler that determine a Zephyr build."""

    zephyr = Path(zephyr_base).resolve()
    workspace = zephyr.parent
    projects = {
        "zephyr": zephyr,
        "cmsis": workspace / "modules/hal/cmsis",
        "cmsis_dsp": workspace / "modules/lib/cmsis-dsp",
        "cmsis_nn": workspace / "modules/lib/cmsis-nn",
        "hal_nordic": workspace / "modules/hal/nordic",
        "mcuboot": workspace / "bootloader/mcuboot",
    }
    revisions = {}
    for name, path in projects.items():
        revision = _git(path, "rev-parse", "HEAD") if path.is_dir() else None
        if revision is not None:
            revisions[name] = revision
    sdk_root = _registered_sdk_root()
    compiler = (
        sdk_root / "arm-zephyr-eabi/bin/arm-zephyr-eabi-gcc"
        if sdk_root is not None
        else None
    )
    compiler_record = None
    if compiler is not None and compiler.is_file():
        compiler_record = file_evidence(compiler, purpose="zephyr_c_compiler")
        compiler_record["version"] = _command_output([str(compiler), "--version"])
    return {
        "schema": "autorole.zephyr-build-environment-v1",
        "module_revisions": revisions,
        "west_version": _command_output(["west", "--version"]),
        "sdk_version": (
            (sdk_root / "sdk_version").read_text(encoding="utf-8").strip()
            if sdk_root is not None and (sdk_root / "sdk_version").is_file()
            else None
        ),
        "compiler": compiler_record,
    }


__all__ = [
    "file_evidence",
    "generator_provenance",
    "repository_state",
    "repository_state_paths",
    "safe_ignored_output",
    "sha256_path",
    "source_snapshot",
    "verify_file_evidence",
    "write_exclusive_json",
    "write_exclusive_json_preserialized",
    "zephyr_build_environment",
]
