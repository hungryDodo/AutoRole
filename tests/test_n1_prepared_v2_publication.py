"""Create-once publication and sealed-test audit attacks for N1 prepared-v2."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import importlib.util
import io
import itertools
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from autorole.data.n1_indoor_prepared_v2 import (
    HEADER_LINE_BYTES_SHA256,
    RAW_RELATIVE_PATH,
    IndoorMetadataRow,
    build_indoor_preparation_plan,
)
from autorole.data.n1_prepared_v2 import canonical_sha256, split_for_group
from autorole.data.n1_prepared_v2_materialization import materialize_observable
from autorole.data.n1_prepared_v2_publication import (
    PublicationReceipt,
    audit_training_visible_files,
    build_publication_files,
    execute_real_publication,
    publish_directory_create_once,
    validate_publication_files,
)
from autorole.data.n1_real_sources import BoundRawRoster
from autorole.data.paths import resolve_data_root
from autorole.experiment.n1_indoor_intel_prepared_v2_contract import load_contract


_TRUSTED_ROSTER: BoundRawRoster | None = None
_SEALED_BY_NODE: list[tuple[str, tuple[str, bytes]]] = []


@pytest.fixture(scope="module", autouse=True)
def _trusted_source_capability() -> object:
    global _TRUSTED_ROSTER, _SEALED_BY_NODE
    anchor = load_contract()["anchors"][0]
    root = resolve_data_root().resolve() / anchor["raw_root_name"]
    with BoundRawRoster(root, anchor["raw_files"]) as roster:
        source = roster[RAW_RELATIVE_PATH]
        selected = list(itertools.islice(source.iter_lines(), 1, 3))
        _TRUSTED_ROSTER = roster
        _SEALED_BY_NODE = [(node, (line.row_id, line.data)) for node, line in zip(("A", "B"), selected)]
        yield
    _TRUSTED_ROSTER = None; _SEALED_BY_NODE = []


def _roster() -> BoundRawRoster:
    assert _TRUSTED_ROSTER is not None
    return _TRUSTED_ROSTER


def _acquisition(split: str, ordinal: int) -> str:
    for index in range(10_000):
        value = f"fixture-{split}-{index}"
        if split_for_group(f"{RAW_RELATIVE_PATH}\x1f{value}\x1f{ordinal}") == split:
            return value
    raise AssertionError("split fixture unavailable")


class _Reader:
    def read_values(self, row_id: str, *, split: str, purpose: str) -> tuple[float, ...]:
        assert split != "test" and purpose == "prepared_v2_observable_payload"
        seed = float(sum(row_id.encode()) % 7 + 1)
        return tuple(seed + index for index in range(5))

    def read_label(self, row_id: str, *, split: str, purpose: str) -> int:
        assert split != "test" and purpose == "post_split_label_attachment"
        return sum(row_id.encode()) % 2


def _bundle() -> object:
    rows: list[IndoorMetadataRow] = []
    timestamp = 1_000_000
    for ordinal, split in enumerate(("train", "val", "test")):
        acquisition = _acquisition(split, ordinal)
        for node in ("A", "B"):
            if split == "test":
                row_id = dict(_sealed_records())[node][0]
            else:
                row_id = f"row-{split}-{node}"
            rows.append(IndoorMetadataRow(row_id, timestamp, acquisition, node))
        timestamp += 10_000_000
    plan = build_indoor_preparation_plan(tuple(rows), header_line_sha256=HEADER_LINE_BYTES_SHA256)
    return materialize_observable(plan, _Reader())


def _sealed_records() -> list[tuple[str, tuple[str, bytes]]]:
    return list(_SEALED_BY_NODE)


def _files() -> dict[str, bytes]:
    bundle = _bundle()
    sealed = [record for _, record in _sealed_records()]
    return build_publication_files(bundle, trusted_roster=_roster(), sealed_test=sealed)


def _validate(files: dict[str, bytes]) -> dict[str, object]:
    return validate_publication_files(files, trusted_roster=_roster())


def _publish(
    parent: Path, name: str, files: dict[str, bytes], **kwargs: object,
) -> PublicationReceipt:
    return publish_directory_create_once(parent, name, files, trusted_roster=_roster(), **kwargs)


def _encode_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def _resign_outer(files: dict[str, bytes]) -> None:
    manifest = json.loads(files["manifest.json"])
    for record in manifest["files"]:
        data = files[record["relative_path"]]
        record["size_bytes"] = len(data)
        record["sha256"] = sha256(data).hexdigest()
    manifest["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    files["manifest.json"] = _encode_json(manifest)


def _coordinated_inner_attack(files: dict[str, bytes], attack: str) -> None:
    if attack == "values":
        path = next(path for path in files if path.endswith("/values.npy"))
        array = np.load(io.BytesIO(files[path]), allow_pickle=False)
        array.fill(0)
        stream = io.BytesIO(); np.save(stream, array, allow_pickle=False); files[path] = stream.getvalue()
    elif attack in {"normalization", "graph", "diagnostics"}:
        files[f"metadata/{attack}.json"] = b"{}\n"
    elif attack in {"groups", "access_log", "source_identities"}:
        files[f"metadata/{attack}.json"] = b"[]\n"
    elif attack == "sealed":
        index = json.loads(files["sealed_test/index.json"])
        blob = bytearray(files["sealed_test/rows.bin"])
        item = index[0]
        cursor = item["frame_offset"]
        row_id_size = struct.unpack_from("<I", blob, cursor)[0]
        cursor += 4 + row_id_size
        raw_size = struct.unpack_from("<Q", blob, cursor)[0]; cursor += 8
        blob[cursor] ^= 1
        raw = bytes(blob[cursor:cursor + raw_size])
        item["raw_sha256"] = sha256(raw).hexdigest()
        files["sealed_test/rows.bin"] = bytes(blob)
        files["sealed_test/index.json"] = _encode_json(index)
    else:
        raise AssertionError(attack)
    _resign_outer(files)


def _fully_resign_sealed_membership(files: dict[str, bytes]) -> None:
    plan = json.loads(files["metadata/plan.json"])
    index = json.loads(files["sealed_test/index.json"])
    blob = bytearray(files["sealed_test/rows.bin"])
    item = index[0]; old_id = item["row_id"]; cursor = item["frame_offset"]
    row_id_size = struct.unpack_from("<I", blob, cursor)[0]; cursor += 4
    id_offset = cursor; cursor += row_id_size
    raw_size = struct.unpack_from("<Q", blob, cursor)[0]; cursor += 8
    blob[cursor] ^= 1; raw = bytes(blob[cursor:cursor + raw_size])
    parts = old_id.split(":"); parts[4] = sha256(raw).hexdigest(); new_id = ":".join(parts)
    assert len(new_id.encode()) == row_id_size
    blob[id_offset:id_offset + row_id_size] = new_id.encode()
    item.update(row_id=new_id, raw_sha256=parts[4])
    target = next(group for group in plan["groups"] if group["split"] == "test")
    next(row for row in target["rows"] if row["row_id"] == old_id)["row_id"] = new_id
    plan["plan_sha256"] = canonical_sha256({key: value for key, value in plan.items() if key != "plan_sha256"})
    artifact = json.loads(files["metadata/artifact.json"])
    artifact["plan_sha256"] = plan["plan_sha256"]
    artifact["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in artifact.items() if key != "manifest_sha256"}
    )
    outer = json.loads(files["manifest.json"])
    outer["plan_sha256"] = plan["plan_sha256"]
    outer["artifact_manifest_sha256"] = artifact["manifest_sha256"]
    files["metadata/plan.json"] = _encode_json(plan)
    files["metadata/artifact.json"] = _encode_json(artifact)
    files["sealed_test/index.json"] = _encode_json(index)
    files["sealed_test/rows.bin"] = bytes(blob)
    files["manifest.json"] = _encode_json(outer)
    _resign_outer(files)


def test_serialization_binds_every_file_and_keeps_test_opaque() -> None:
    files = _files()
    manifest = _validate(files)
    assert set(files) == {record["relative_path"] for record in manifest["files"]} | {"manifest.json"}
    assert manifest["test_payload_training_visible"] is False
    for _, (_, raw) in _sealed_records():
        assert raw in files["sealed_test/rows.bin"]
        assert not any(path.startswith("observable/") and raw in data for path, data in files.items())
    assert all(record["sha256"] == sha256(files[record["relative_path"]]).hexdigest()
               for record in manifest["files"])


@pytest.mark.parametrize("attack", ["bytes", "extra", "missing", "path", "manifest", "cross"])
def test_publication_file_roster_and_hash_attacks_fail(attack: str) -> None:
    files = _files()
    if attack == "bytes":
        files["metadata/plan.json"] += b"x"
    elif attack == "extra":
        files["extra.bin"] = b"x"
    elif attack == "missing":
        del files["metadata/plan.json"]
    else:
        manifest = json.loads(files["manifest.json"])
        if attack == "path":
            manifest["files"][0]["relative_path"] = "../escape"
        elif attack == "cross":
            manifest["plan_sha256"] = "0" * 64
        else:
            manifest["test_payload_training_visible"] = True
        manifest["manifest_sha256"] = canonical_sha256(
            {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        )
        files["manifest.json"] = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    with pytest.raises(ValueError, match="identity|roster|cover|relative|path|cross|reconstructed"):
        _validate(files)


@pytest.mark.parametrize(
    "attack",
    ["values", "normalization", "graph", "diagnostics", "groups", "access_log", "source_identities", "sealed"],
)
def test_coordinated_outer_resign_cannot_bypass_inner_evidence_validation(
    tmp_path: Path, attack: str,
) -> None:
    files = _files()
    _coordinated_inner_attack(files, attack)
    with pytest.raises(ValueError):
        _validate(files)
    with pytest.raises(ValueError):
        _publish(tmp_path, f"attack-{attack}", files)
    assert list(tmp_path.iterdir()) == []


def test_fully_resigned_sealed_row_still_requires_pinned_source_membership() -> None:
    files = _files(); _fully_resign_sealed_membership(files)
    with pytest.raises(ValueError, match="source|membership|row"):
        _validate(files)


@pytest.mark.parametrize("field", ["size_bytes", "device", "inode"])
def test_resigned_source_stat_claim_is_not_self_authenticating(field: str) -> None:
    files = _files(); identities = json.loads(files["metadata/source_identities.json"])
    identities[0][field] += 1
    files["metadata/source_identities.json"] = _encode_json(identities); _resign_outer(files)
    with pytest.raises(ValueError, match="source identity|stat|roster"):
        _validate(files)


@pytest.mark.parametrize("suffix", [b" ", b'\n{"ignored":true}'])
def test_outer_manifest_rejects_trailing_json_bytes(suffix: bytes) -> None:
    files = _files(); files["manifest.json"] += suffix
    with pytest.raises(ValueError, match="canonical|manifest"):
        _validate(files)


def test_outer_manifest_rejects_duplicate_keys_even_when_last_value_is_valid() -> None:
    files = _files(); files["manifest.json"] = b'{"schema":"attacker",' + files["manifest.json"][1:]
    with pytest.raises(ValueError, match="canonical|manifest"):
        _validate(files)


def test_create_once_atomic_publish_and_training_open_log(tmp_path: Path) -> None:
    files = _files()
    receipt = _publish(tmp_path, "fixture.prepared-v2.abc", files)
    published = receipt.directory
    assert published.is_dir()
    assert not list(tmp_path.glob(".*.lease")) and not list(tmp_path.glob(".*.staging.*"))
    audit = audit_training_visible_files(receipt)
    manifest = json.loads(files["manifest.json"])
    expected = ["manifest.json"] + [
        record["relative_path"] for record in manifest["files"]
        if record["scope"] == "observable_or_metadata"
    ]
    assert audit["opened_paths"] == expected
    assert audit["sealed_test_paths_opened"] == []
    assert all(not path.startswith("sealed_test/") for path in audit["opened_paths"])
    with pytest.raises(FileExistsError, match="already exists"):
        _publish(tmp_path, "fixture.prepared-v2.abc", files)


def test_preexisting_lease_blocks_without_stage_or_overwrite(tmp_path: Path) -> None:
    files = _files()
    lease = tmp_path / ".blocked.lease"
    lease.write_text("simulated abruptly terminated publisher")
    with pytest.raises(FileExistsError):
        _publish(tmp_path, "blocked", files)
    assert lease.read_text() == "simulated abruptly terminated publisher"
    assert not (tmp_path / "blocked").exists()
    assert not list(tmp_path.glob(".blocked.staging.*"))


def test_controlled_crash_cleans_lease_and_stage(tmp_path: Path) -> None:
    def crash() -> None:
        raise RuntimeError("fault injection after fsync")

    with pytest.raises(RuntimeError, match="fault injection"):
        _publish(tmp_path, "crash", _files(), before_publish=crash)
    assert list(tmp_path.iterdir()) == []


def test_parent_path_swap_is_detected_and_old_stage_cleaned(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    moved = tmp_path / "held-parent"

    def swap() -> None:
        parent.rename(moved)
        parent.mkdir()

    with pytest.raises(ValueError, match="parent identity changed"):
        _publish(parent, "swap", _files(), before_publish=swap)
    assert list(parent.iterdir()) == []
    assert list(moved.iterdir()) == []


def test_post_rename_parent_swap_rolls_back_final_from_held_parent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from autorole.data import n1_prepared_v2_publication as module

    parent = tmp_path / "parent"; parent.mkdir()
    moved = tmp_path / "held-parent"
    original = module._rename_noreplace

    def rename_then_swap(parent_fd: int, source: str, destination: str) -> None:
        original(parent_fd, source, destination)
        parent.rename(moved); parent.mkdir()

    monkeypatch.setattr(module, "_rename_noreplace", rename_then_swap)
    with pytest.raises(ValueError, match="parent identity changed"):
        _publish(parent, "post-rename", _files())
    assert list(parent.iterdir()) == []
    assert list(moved.iterdir()) == []


def test_post_rename_reopen_detects_same_size_sealed_tamper_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from autorole.data import n1_prepared_v2_publication as module

    original = module._rename_noreplace

    def rename_then_tamper(parent_fd: int, source: str, destination: str) -> None:
        original(parent_fd, source, destination)
        sealed = tmp_path / destination / "sealed_test" / "rows.bin"
        sealed.chmod(0o600)
        changed = bytearray(sealed.read_bytes()); changed[-2] ^= 1
        sealed.write_bytes(changed); sealed.chmod(0o400)

    monkeypatch.setattr(module, "_rename_noreplace", rename_then_tamper)
    with pytest.raises(ValueError, match="bytes changed"):
        _publish(tmp_path, "post-rename-tamper", _files())
    assert list(tmp_path.iterdir()) == []


def test_staged_symlink_swap_fails_before_publish(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")

    def attack() -> None:
        stage = next(tmp_path.glob(".symlink.staging.*"))
        victim = stage / "metadata" / "plan.json"
        victim.unlink()
        victim.symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        _publish(tmp_path, "symlink", _files(), before_publish=attack)
    assert outside.read_bytes() == b"outside"
    assert not (tmp_path / "symlink").exists()
    assert not list(tmp_path.glob(".symlink.*"))


def test_symlink_parent_and_unsafe_leaf_fail_closed(tmp_path: Path) -> None:
    real = tmp_path / "real"; real.mkdir()
    linked = tmp_path / "linked"; linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="non-symlink"):
        _publish(linked, "x", _files())
    with pytest.raises(ValueError, match="unsafe"):
        _publish(real, "../x", _files())


def test_training_audit_rejects_visible_tamper_but_never_opens_sealed(tmp_path: Path) -> None:
    receipt = _publish(tmp_path, "tamper", _files()); published = receipt.directory
    plan = published / "metadata" / "plan.json"
    plan.chmod(0o600)
    plan.write_bytes(plan.read_bytes() + b"x")
    with pytest.raises(ValueError, match="identity changed|seal"):
        audit_training_visible_files(receipt)


def test_training_audit_rejects_unmanifested_and_same_size_sealed_tamper(tmp_path: Path) -> None:
    receipt = _publish(tmp_path, "audit-attacks", _files()); published = receipt.directory
    (published / "metadata").chmod(0o700)
    extra = published / "metadata" / "unmanifested.bin"
    extra.write_bytes(b"extra")
    with pytest.raises(ValueError):
        audit_training_visible_files(receipt)
    extra.unlink()
    sealed = published / "sealed_test" / "rows.bin"
    sealed.chmod(0o600)
    changed = bytearray(sealed.read_bytes()); changed[-2] ^= 1
    sealed.write_bytes(changed)
    with pytest.raises(ValueError):
        audit_training_visible_files(receipt)


def test_training_audit_rejects_same_size_new_inode_even_after_mode_time_reseal(tmp_path: Path) -> None:
    receipt = _publish(tmp_path, "new-inode", _files()); published = receipt.directory
    sealed_dir = published / "sealed_test"; sealed = sealed_dir / "rows.bin"
    original_inode = sealed.stat().st_ino; data = sealed.read_bytes()
    sealed_dir.chmod(0o700); sealed.unlink(); sealed.write_bytes(data); sealed.chmod(0o400); sealed_dir.chmod(0o500)
    assert sealed.stat().st_ino != original_inode and sealed.stat().st_size == len(data)
    with pytest.raises(ValueError, match="inode|receipt|binding"):
        audit_training_visible_files(receipt)


def test_training_audit_rechecks_sealed_binding_after_visible_open_toctou(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from autorole.data import n1_prepared_v2_publication as module

    receipt = _publish(tmp_path, "audit-toctou", _files()); published = receipt.directory
    sealed_dir = published / "sealed_test"; sealed = sealed_dir / "rows.bin"
    original = module._open_file_below
    attacked = False

    def replace_then_open(root_fd: int, parts: tuple[str, ...]) -> int:
        nonlocal attacked
        if not attacked:
            attacked = True; data = sealed.read_bytes(); sealed_dir.chmod(0o700)
            sealed.unlink(); sealed.write_bytes(data); sealed.chmod(0o400); sealed_dir.chmod(0o500)
        return original(root_fd, parts)

    monkeypatch.setattr(module, "_open_file_below", replace_then_open)
    with pytest.raises(ValueError, match="identity changed|receipt.*binding"):
        audit_training_visible_files(receipt)
    assert attacked


def test_training_audit_rejects_visible_hardlink_to_sealed_before_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from autorole.data import n1_prepared_v2_publication as module

    receipt = _publish(tmp_path, "hardlink", _files()); published = receipt.directory
    sealed = published / "sealed_test" / "rows.bin"
    plan = published / "metadata" / "plan.json"
    (published / "metadata").chmod(0o700)
    plan.unlink(); plan.hardlink_to(sealed)
    manifest_path = published / "manifest.json"
    manifest_path.chmod(0o600)
    manifest = json.loads(manifest_path.read_bytes())
    record = next(item for item in manifest["files"] if item["relative_path"] == "metadata/plan.json")
    record["size_bytes"] = sealed.stat().st_size
    record["sha256"] = sha256(sealed.read_bytes()).hexdigest()
    manifest["manifest_sha256"] = canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_encode_json(manifest))
    sealed_inode = sealed.stat().st_ino
    opened: list[int] = []
    original = module._open_file_below

    def recording_open(root_fd: int, parts: tuple[str, ...]) -> int:
        descriptor = original(root_fd, parts)
        opened.append(__import__("os").fstat(descriptor).st_ino)
        return descriptor

    monkeypatch.setattr(module, "_open_file_below", recording_open)
    with pytest.raises(ValueError):
        audit_training_visible_files(receipt)
    assert sealed_inode not in opened


def test_real_execute_is_disabled_before_any_caller_argument_access() -> None:
    class Poison:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError("execute inspected caller-controlled path or source")

    with pytest.raises(PermissionError, match="disabled pending independent review"):
        execute_real_publication(Poison(), data_root=Poison())


def test_public_entry_points_reload_strict_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autorole.data import n1_prepared_v2_publication as module

    files = _files()
    monkeypatch.setattr(module._frozen_contract, "load_contract", lambda: (_ for _ in ()).throw(ValueError("sentinel")))
    for call in (
        lambda: module.build_publication_files(object(), trusted_roster=_roster(), sealed_test=[]),
        lambda: validate_publication_files(files, trusted_roster=_roster()),
        lambda: publish_directory_create_once(tmp_path, "x", files, trusted_roster=_roster()),
        lambda: audit_training_visible_files(tmp_path),
        lambda: execute_real_publication(),
    ):
        with pytest.raises(ValueError, match="sentinel"):
            call()


def test_cli_dry_run_prints_report_and_execute_short_circuits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_n1_indoor_intel_v2.py"
    spec = importlib.util.spec_from_file_location("n1_prepare_cli_fixture", script)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    report = {"schema": "fixture", "writes_performed": False}
    monkeypatch.setattr(cli, "build_real_dry_plan", lambda dataset, data_root=None: {**report, "dataset": dataset})
    assert cli.main(["--dataset", "indoor_fire"]) == 0
    assert json.loads(capsys.readouterr().out) == {**report, "dataset": "indoor_fire"}
    monkeypatch.setattr(cli, "build_real_dry_plan", lambda *args, **kwargs: pytest.fail("dry planner called"))
    monkeypatch.setattr(
        cli, "execute_real_publication",
        lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError("disabled")),
    )
    with pytest.raises(PermissionError, match="disabled"):
        cli.main(["--dataset", "intel_lab", "--execute"])
