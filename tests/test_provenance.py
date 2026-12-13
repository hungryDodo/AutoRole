from __future__ import annotations

import hashlib
from pathlib import Path
import os
import stat
import subprocess
from types import SimpleNamespace

import pytest

from autorole.utils.provenance import (
    file_evidence,
    repository_state,
    sha256_path,
    source_snapshot,
    verify_file_evidence,
    write_exclusive_json,
)


@pytest.mark.parametrize("case", ["match", "modified", "outside", "git_failure"])
def test_committed_bytes_preserves_launch_identity(tmp_path: Path, monkeypatch, case: str) -> None:
    import autorole.utils.provenance as provenance

    root = tmp_path / "repo"
    root.mkdir()
    path = root / "config.yaml" if case != "outside" else tmp_path / "foreign.yaml"
    path.write_bytes(b"working bytes")
    calls = []

    def check_output(command, *, cwd):
        calls.append((command, cwd))
        if case == "git_failure":
            raise subprocess.CalledProcessError(128, command)
        return b"different bytes" if case == "modified" else b"working bytes"

    monkeypatch.setattr(provenance.subprocess, "check_output", check_output)
    if case == "outside":
        with pytest.raises(ValueError):
            provenance.committed_bytes(path, root, "retained-launch-head")
        assert calls == []
    else:
        if case == "modified":
            with pytest.raises(RuntimeError, match="config.yaml differs from the launch commit"):
                provenance.committed_bytes(path, root, "retained-launch-head")
        elif case == "git_failure":
            with pytest.raises(subprocess.CalledProcessError):
                provenance.committed_bytes(path, root, "retained-launch-head")
        else:
            assert provenance.committed_bytes(path, root, "retained-launch-head") == b"working bytes"
        assert calls == [(["git", "show", "retained-launch-head:config.yaml"], root)]
    assert path.read_bytes() == b"working bytes"


@pytest.mark.parametrize('case', ['ignored', 'outside', 'existing', 'broken_symlink', 'live_symlink', 'unignored', 'git_failure'])
def test_safe_ignored_output_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    import autorole.utils.provenance as provenance
    root = tmp_path / 'repo'; output = root / 'outputs'; output.mkdir(parents=True)
    path = output / 'result.json'
    if case == 'outside': path = root / 'outside.json'
    if case == 'existing': path.write_text('unchanged')
    if case == 'broken_symlink': path.symlink_to(root / 'missing')
    if case == 'live_symlink':
        target = root / 'target'; target.write_text('unchanged'); path.symlink_to(target)
    calls = []
    def run(args, *, cwd, check):
        calls.append((args, cwd, check))
        if case == 'git_failure': raise OSError('git failed')
        return SimpleNamespace(returncode=1 if case == 'unignored' else 0)
    monkeypatch.setattr(provenance.subprocess, 'run', run)
    if case == 'ignored':
        assert provenance.safe_ignored_output(path, output, root) == path.resolve(strict=False)
        assert not path.exists()
    elif case == 'git_failure':
        with pytest.raises(OSError, match='git failed'): provenance.safe_ignored_output(path, output, root)
    else:
        with pytest.raises(FileExistsError, match='unsafe, tracked, or existing output'):
            provenance.safe_ignored_output(path, output, root)
    assert calls == [(['git', 'check-ignore', '-q', str(path)], root, False)]
    if case == 'existing': assert path.read_text() == 'unchanged'
    if case == 'live_symlink': assert target.read_text() == 'unchanged' and path.is_symlink()
    if case == 'broken_symlink': assert path.is_symlink() and not (root / 'missing').exists()


def test_safe_ignored_output_respects_real_git_tracking_without_creating_output(tmp_path: Path) -> None:
    from autorole.utils.provenance import safe_ignored_output

    repository = tmp_path / "repository"
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    (repository / ".gitignore").write_text("outputs/\n", encoding="utf-8")
    output = repository / "outputs"
    candidate = output / "result.json"
    assert safe_ignored_output(candidate, output, repository) == candidate
    assert not output.exists()
    output.mkdir()
    tracked = output / "tracked.json"
    tracked.write_text("protected", encoding="utf-8")
    subprocess.run(["git", "add", "--force", "outputs/tracked.json"], cwd=repository, check=True)
    tracked.unlink()  # Still tracked in the index despite having an ignored parent.
    with pytest.raises(FileExistsError, match="unsafe, tracked, or existing output"):
        safe_ignored_output(tracked, output, repository)
    assert not tracked.exists() and not candidate.exists()


@pytest.mark.parametrize("raw,expected,error", [
    (b'{"nested":{"values":[1,null,true]}}', {"nested": {"values": [1, None, True]}}, None),
    ('{"word":"é"}'.encode("utf-16"), {"word": "é"}, None),
    (b'\xef\xbb\xbf{}', {}, None),
    (b'{"x":1,"x":2}', None, "duplicate JSON key in fixture: x"),
    (b'{"nested":{"x":1,"x":2}}', None, "duplicate JSON key in fixture: x"),
    (b'{"x":NaN}', None, "NaN"),
    (b'{"x":Infinity}', None, "Infinity"),
    (b'{"x":-Infinity}', None, "-Infinity"),
    (b'[]', None, "fixture is not a JSON object"),
    (b'null', None, "fixture is not a JSON object"),
    (b'{"x":', None, "Expecting value"),
])
def test_strict_json_object_preserves_legacy_validation(raw, expected, error) -> None:
    import autorole.utils.provenance as provenance

    if error is None:
        assert provenance.strict_json_object(raw, "fixture") == expected
    else:
        with pytest.raises(ValueError, match=error):
            provenance.strict_json_object(raw, "fixture")


def test_preserialized_writer_bytes_private_umask_and_no_fsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    monkeypatch.setattr(os, "fsync", lambda _: pytest.fail("unexpected fsync"))
    path = tmp_path / "nested" / "result.json"
    previous = os.umask(0)
    try:
        provenance.write_exclusive_json_preserialized(path, {"z": 1, "a": "é"})
    finally:
        os.umask(previous)
    assert path.read_bytes() == b'{\n  "a": "\\u00e9",\n  "z": 1\n}\n'
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_preserialized_writer_cloexec_matches_legacy_python_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    original = os.open
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    legacy = original(tmp_path / "legacy.json", flags, 0o600)
    try:
        legacy_inheritable = os.get_inheritable(legacy)
    finally:
        os.close(legacy)
    observed = []
    def open_and_check(*args, **kwargs):
        descriptor = original(*args, **kwargs)
        observed.append(os.get_inheritable(descriptor))
        return descriptor
    monkeypatch.setattr(os, "open", open_and_check)
    provenance.write_exclusive_json_preserialized(tmp_path / "shared.json", {})
    assert observed == [legacy_inheritable] == [False]


def test_preserialized_writer_without_optional_cloexec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    monkeypatch.delattr(os, "O_CLOEXEC", raising=False)
    output = tmp_path / "result.json"
    provenance.write_exclusive_json_preserialized(output, {"x": 1})
    assert output.read_bytes() == b'{\n  "x": 1\n}\n'
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


@pytest.mark.parametrize("payload,error", [({"x": float("nan")}, ValueError), ({"x": object()}, TypeError)])
def test_preserialized_writer_rejects_before_parent_creation(tmp_path: Path, payload, error) -> None:
    import autorole.utils.provenance as provenance

    path = tmp_path / "absent" / "result.json"
    with pytest.raises(error):
        provenance.write_exclusive_json_preserialized(path, payload)
    assert not path.parent.exists()


def test_preserialized_writer_preserves_existing_and_dangling_symlink(tmp_path: Path) -> None:
    import autorole.utils.provenance as provenance

    existing = tmp_path / "existing.json"
    existing.write_bytes(b"original")
    link = tmp_path / "dangling.json"
    link.symlink_to(tmp_path / "missing")
    for path in (existing, link):
        with pytest.raises(FileExistsError):
            provenance.write_exclusive_json_preserialized(path, {"new": True})
    assert existing.read_bytes() == b"original" and link.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_preserialized_writer_failed_write_removes_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    original = os.fdopen
    class BrokenStream:
        def __init__(self, descriptor, mode):
            self.stream = original(descriptor, mode)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def write(self, raw):
            self.stream.write(raw[:1])
            raise OSError("write failed")
    monkeypatch.setattr(os, "fdopen", BrokenStream)
    path = tmp_path / "result.json"
    with pytest.raises(OSError, match="write failed"):
        provenance.write_exclusive_json_preserialized(path, {"x": 1})
    assert not path.exists()


def test_exathlon_reuses_the_shared_hash_implementation() -> None:
    from autorole.data import exathlon
    assert exathlon._sha256 is sha256_path


@pytest.mark.parametrize("payload", [b"", b"source bytes\x00\xff", b"x" * (2 * 1024 * 1024 + 7)],
                         ids=["empty", "binary", "two-stream-chunks-plus-seven"])
def test_shared_file_hash_streaming_boundaries(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "source.bin"
    path.write_bytes(payload)
    link = tmp_path / "source-link.bin"
    link.symlink_to(path)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_path(path) == sha256_path(str(path)) == sha256_path(link) == expected
    with pytest.raises(FileNotFoundError):
        sha256_path(tmp_path / "missing.bin")


def test_file_evidence_detects_content_changes(tmp_path: Path) -> None:
    artifact = tmp_path / "image.hex"
    artifact.write_bytes(b"first")
    evidence = file_evidence(
        artifact, purpose="flashable_intel_hex", reproducible=True
    )

    assert verify_file_evidence(evidence) == artifact.resolve()
    artifact.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256 changed"):
        verify_file_evidence(evidence)


def test_source_snapshot_binds_names_and_contents(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    source = root / "source"
    source.mkdir(parents=True)
    (source / "one.cpp").write_text("one\n", encoding="utf-8")
    first = source_snapshot(root, ["source"])

    (source / "one.cpp").write_text("two\n", encoding="utf-8")
    second = source_snapshot(root, ["source"])

    assert first["file_count"] == 1
    assert first["sha256"] != second["sha256"]


def test_exclusive_json_preserves_existing_files_and_dangling_symlinks(tmp_path: Path) -> None:
    existing = tmp_path / "existing.json"
    existing.write_text("original", encoding="utf-8")
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "missing")
    for path in (existing, dangling):
        with pytest.raises(FileExistsError):
            write_exclusive_json(path, {"new": True})
    assert existing.read_text(encoding="utf-8") == "original"
    assert dangling.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_exclusive_json_private_sorted_bytes_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "nested" / "result.json"
    write_exclusive_json(path, {"z": 1, "a": True})
    assert path.read_bytes() == b'{\n  "a": true,\n  "z": 1\n}\n'
    assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0
    invalid = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        write_exclusive_json(invalid, {"value": float("nan")})
    assert not invalid.exists()

    def fail_fsync(_fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    incomplete = tmp_path / "incomplete.json"
    with pytest.raises(OSError, match="fsync failed"):
        write_exclusive_json(incomplete, {"value": 1})
    assert not incomplete.exists()


@pytest.mark.parametrize("status", [
    "",
    " M tracked\n?? z-last\n?? a first\nR  old -> new\n",
    '?? "quoted path"\n M leading\n\n?? duplicate\n?? duplicate\n',
])
def test_repository_state_paths_preserves_partition_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    import autorole.utils.provenance as provenance

    calls = []
    monkeypatch.setattr(provenance, "repository_state", lambda root: (calls.append(root) or ("head", status)))
    helper = getattr(provenance, "repository_state_paths", None)
    assert callable(helper)
    lines = status.splitlines()
    assert helper(tmp_path) == (
        "head",
        tuple(line for line in lines if not line.startswith("?? ")),
        tuple(sorted(line[3:] for line in lines if line.startswith("?? "))),
    )
    assert calls == [tmp_path]


def test_repository_state_preserves_raw_status_and_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        output = "abc123\n" if command[1] == "rev-parse" else " M tracked\n?? untracked\n"
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(subprocess, "run", run)
    assert repository_state(tmp_path) == ("abc123", " M tracked\n?? untracked\n")
    assert calls == [
        (["git", "rev-parse", "HEAD"], {"cwd": tmp_path, "check": True, "capture_output": True, "text": True}),
        (["git", "status", "--porcelain=v1", "--untracked-files=all"], {"cwd": tmp_path, "check": True, "capture_output": True, "text": True}),
    ]

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        repository_state(tmp_path)


@pytest.mark.parametrize("status", ["", " M tracked\n?? untracked\n", "R  old -> new\r\n", "?? 数据\n"])
def test_repository_state_lines_preserves_historical_calls_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    from autorole.utils.provenance import repository_state_lines

    calls = []

    def check_output(command, **kwargs):
        calls.append((command, kwargs))
        return " abc123\n" if command[1] == "rev-parse" else status

    monkeypatch.setattr(subprocess, "check_output", check_output)
    assert repository_state_lines(tmp_path) == ("abc123", tuple(status.splitlines()))
    assert calls == [
        (["git", "rev-parse", "HEAD"], {"cwd": tmp_path, "text": True}),
        (["git", "status", "--porcelain=v1", "--untracked-files=all"], {"cwd": tmp_path, "text": True}),
    ]


@pytest.mark.parametrize("failed_call", [1, 2])
def test_repository_state_lines_preserves_git_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_call: int,
) -> None:
    from autorole.utils.provenance import repository_state_lines

    calls = []
    error = subprocess.CalledProcessError(128, ["git"], output="failure")

    def check_output(command, **kwargs):
        calls.append(command)
        if len(calls) == failed_call:
            raise error
        return "head\n"

    monkeypatch.setattr(subprocess, "check_output", check_output)
    with pytest.raises(subprocess.CalledProcessError) as captured:
        repository_state_lines(tmp_path)
    assert captured.value is error
    assert len(calls) == failed_call
