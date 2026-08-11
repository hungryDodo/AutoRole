from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest

import autorole.experiment.evidence_registry as evidence_registry
from autorole.experiment.evidence_registry import (
    EvidenceRegistryError,
    add_record_once,
    audit_local_artifacts,
    inspect_local_artifact,
    load_registry,
    validate_registry,
)


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/evidence/registry.json"
SCHEMA = ROOT / "configs/evidence/registry.schema.json"


def _seed_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _record(record_id: str = "AR-EV-9000", status: str = "provisional") -> dict:
    return {
        "id": record_id,
        "title": "Synthetic registry test record",
        "status": status,
        "supersedes": [],
        "artifact": {
            "path": "tmp/evidence.json",
            "sha256": "a" * 64,
            "source_report_snapshot_sha256": None,
        },
        "retention": {
            "state": "local_ignored",
            "recoverability": "local_only",
            "tombstone_path": None,
        },
        "local": {
            "state": "not_checked",
            "observed_sha256": None,
        },
        "claims": {
            "allow": ["evidence_governance"],
            "deny": [
                "artifact_availability_guaranteed",
                "paper_eligibility_inferred_from_local_presence",
                "source_report_snapshot_bound",
            ],
        },
        "paper_eligibility": {
            "status": "not_assessed",
            "authority_sha256": None,
        },
    }


def test_seed_registry_is_compact_and_covers_all_required_states() -> None:
    assert SCHEMA.is_file()
    registry = load_registry(REGISTRY)
    assert {record["status"] for record in registry["records"]} == {
        "valid",
        "negative",
        "invalid",
        "provisional",
    }
    assert REGISTRY.stat().st_size < 32_000

    for record in registry["records"]:
        assert record["claims"]["allow"]
        assert record["claims"]["deny"]
        assert "paper_eligibility_inferred_from_local_presence" in record["claims"]["deny"]
        assert set(record["artifact"]) == {
            "path",
            "sha256",
            "source_report_snapshot_sha256",
        }
        assert set(record["retention"]) == {
            "state",
            "recoverability",
            "tombstone_path",
        }
        assert set(record["local"]) == {"state", "observed_sha256"}


def test_schema_rejects_duplicates_bad_hashes_and_implicit_claim_scope() -> None:
    registry = _seed_registry()

    duplicate = deepcopy(registry)
    duplicate["records"].append(deepcopy(duplicate["records"][0]))
    with pytest.raises(EvidenceRegistryError, match="duplicate evidence id"):
        validate_registry(duplicate)

    bad_hash = deepcopy(registry)
    bad_hash["records"][0]["artifact"]["sha256"] = "ABC123"
    with pytest.raises(EvidenceRegistryError, match="sha256"):
        validate_registry(bad_hash)

    implicit_claims = deepcopy(registry)
    del implicit_claims["records"][0]["claims"]["deny"]
    with pytest.raises(EvidenceRegistryError, match="claims"):
        validate_registry(implicit_claims)

    relaxed_schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    relaxed_schema["$defs"]["record"]["properties"]["status"]["enum"].append("discarded")
    with pytest.raises(EvidenceRegistryError, match="canonical policy"):
        validate_registry(registry, relaxed_schema)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda schema: schema.update(additionalProperties=True),
        lambda schema: schema.update(unrecognized_policy="attacker-controlled"),
        lambda schema: schema["$defs"]["sha256"].update(pattern=".*"),
        lambda schema: schema["$defs"]["record"].update(additionalProperties=True),
    ],
)
def test_schema_rejects_every_policy_mutation(mutation) -> None:
    registry = _seed_registry()
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    mutation(schema)
    with pytest.raises(EvidenceRegistryError, match="canonical policy"):
        validate_registry(registry, schema)


def test_canonical_seed_records_cannot_be_deleted_or_mutated() -> None:
    registry = _seed_registry()
    missing_history = deepcopy(registry)
    missing_history["records"] = [
        row for row in missing_history["records"] if row["status"] not in {"negative", "invalid"}
    ]
    with pytest.raises(EvidenceRegistryError, match="canonical seed"):
        validate_registry(missing_history)

    for field, value in [
        ("status", "provisional"),
        ("claims", _record()["claims"]),
        (
            "retention",
            {"state": "metadata_only", "recoverability": "not_recoverable", "tombstone_path": None},
        ),
    ]:
        changed = deepcopy(registry)
        changed["records"][0][field] = value
        with pytest.raises(EvidenceRegistryError, match="canonical seed"):
            validate_registry(changed)


def test_claim_vocabulary_and_paper_authority_are_fail_closed() -> None:
    registry = _seed_registry()
    broad_claim = deepcopy(registry)
    broad_claim["records"][0]["claims"]["allow"].append("all_paper_claims_proven")
    with pytest.raises(EvidenceRegistryError, match="claim tokens"):
        validate_registry(broad_claim)

    self_authorized = deepcopy(registry)
    self_authorized["records"][0]["paper_eligibility"] = {
        "status": "eligible",
        "authority_sha256": "f" * 64,
    }
    with pytest.raises(EvidenceRegistryError, match="not_assessed"):
        validate_registry(self_authorized)


def test_paths_and_retention_combinations_are_fail_closed() -> None:
    registry = _seed_registry()
    private_raw = deepcopy(registry)
    private_raw["records"].append(_record("AR-EV-9001"))
    row = private_raw["records"][-1]
    row["artifact"]["path"] = "private/sealed/raw.bin"
    with pytest.raises(EvidenceRegistryError, match="sensitive or bulky"):
        validate_registry(private_raw)

    too_long = deepcopy(registry)
    too_long["records"].append(_record("AR-EV-9002"))
    too_long["records"][-1]["artifact"]["path"] = "evidence/" + "x" * 512
    with pytest.raises(EvidenceRegistryError, match="path exceeds"):
        validate_registry(too_long)

    incoherent = deepcopy(registry)
    incoherent["records"].append(_record("AR-EV-9003"))
    incoherent["records"][-1]["retention"]["recoverability"] = "fresh_clone"
    with pytest.raises(EvidenceRegistryError, match="local_ignored"):
        validate_registry(incoherent)


def test_source_snapshot_binding_is_explicitly_unknown_and_denied() -> None:
    registry = load_registry(REGISTRY)
    for record in registry["records"]:
        assert record["artifact"]["source_report_snapshot_sha256"] is None
        assert "source_report_snapshot_bound" in record["claims"]["deny"]

    invented = deepcopy(registry)
    invented["records"].append(_record("AR-EV-9004"))
    invented["records"][-1]["artifact"]["source_report_snapshot_sha256"] = "b" * 64
    with pytest.raises(EvidenceRegistryError, match="source report snapshot"):
        validate_registry(invented)


def test_local_missing_and_hash_mismatch_are_distinct(tmp_path: Path) -> None:
    record = _record()
    assert inspect_local_artifact(record, workspace_root=tmp_path) == {
        "state": "missing",
        "observed_sha256": None,
    }

    artifact = tmp_path / "tmp/evidence.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("different bytes", encoding="utf-8")
    observed = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert inspect_local_artifact(record, workspace_root=tmp_path) == {
        "state": "hash_mismatch",
        "observed_sha256": observed,
    }


def test_add_record_is_create_once_and_preserves_existing_negative(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    source = _seed_registry()
    path.write_text(json.dumps(source), encoding="utf-8")
    negative_before = next(row for row in source["records"] if row["status"] == "negative")

    new_record = _record()
    add_record_once(path, new_record)
    updated = load_registry(path)
    assert updated["records"][-1] == new_record
    assert next(row for row in updated["records"] if row["id"] == negative_before["id"]) == negative_before

    bytes_before = path.read_bytes()
    with pytest.raises(EvidenceRegistryError, match="duplicate evidence id"):
        add_record_once(path, new_record)
    assert path.read_bytes() == bytes_before


def test_official_add_rejects_failed_git_retention_audit_before_write(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    path.write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(EvidenceRegistryError, match="local/Git retention audit"):
        add_record_once(path, _record(), workspace_root=ROOT)
    assert path.read_bytes() == before


def test_concurrent_add_rejects_one_writer_without_lost_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "registry.json"
    path.write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")
    records = [_record("AR-EV-9010"), _record("AR-EV-9011")]

    def add(record: dict) -> str:
        try:
            add_record_once(path, record)
        except EvidenceRegistryError:
            return "rejected"
        return "added"

    entered = Event()
    release = Event()
    original_load = evidence_registry.load_registry

    def delayed_load(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=2)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(evidence_registry, "load_registry", delayed_load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(add, records[0])
        assert entered.wait(timeout=2)
        second = pool.submit(add, records[1])
        assert second.result(timeout=2) == "rejected"
        release.set()
        outcomes = [first.result(timeout=2), "rejected"]
    assert sorted(outcomes) == ["added", "rejected"]
    added = {row["id"] for row in original_load(path)["records"]} & {
        "AR-EV-9010",
        "AR-EV-9011",
    }
    assert len(added) == 1


def test_supersession_rejects_status_downgrade() -> None:
    registry = _seed_registry()
    predecessor = _record("AR-EV-9001", status="valid")
    registry["records"].append(predecessor)
    downgrade = _record("AR-EV-9002", status="provisional")
    downgrade["supersedes"] = [predecessor["id"]]
    registry["records"].append(downgrade)
    with pytest.raises(EvidenceRegistryError, match="status transition"):
        validate_registry(registry)


def test_new_id_cannot_relabel_an_existing_artifact_without_supersession() -> None:
    registry = _seed_registry()
    alias = _record("AR-EV-9020", status="provisional")
    alias["artifact"] = deepcopy(registry["records"][0]["artifact"])
    alias["retention"] = deepcopy(registry["records"][0]["retention"])
    alias["local"] = deepcopy(registry["records"][0]["local"])
    registry["records"].append(alias)
    with pytest.raises(EvidenceRegistryError, match="artifact identity"):
        validate_registry(registry)


def test_json_duplicate_keys_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "registry.json"
    path.write_text(
        '{"schema":"autorole.evidence-registry.v1",'
        '"schema":"autorole.evidence-registry.v1",'
        '"registry_id":"duplicate-key","claim_policy":{},"records":[]}',
        encoding="utf-8",
    )
    with pytest.raises(EvidenceRegistryError, match="duplicate JSON key"):
        load_registry(path)


def test_cli_validate_and_add_dry_run_are_non_mutating(tmp_path: Path) -> None:
    validate = subprocess.run(
        [sys.executable, "scripts/evidence_registry.py", "validate"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(validate.stdout)["registry_valid"] is True

    registry_path = tmp_path / "registry.json"
    registry_path.write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")
    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(_record()), encoding="utf-8")
    before = registry_path.read_bytes()
    add = subprocess.run(
        [
            sys.executable,
            "scripts/evidence_registry.py",
            "--registry",
            str(registry_path),
            "add",
            "--record",
            str(record_path),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(add.stdout)["dry_run"] is True
    assert registry_path.read_bytes() == before


def test_cli_non_dry_add_cannot_overwrite_external_registry(tmp_path: Path) -> None:
    registry_path = tmp_path / "outside" / "registry.json"
    registry_path.parent.mkdir()
    registry_path.write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")
    record_path = tmp_path / "record.json"
    record_path.write_text(json.dumps(_record()), encoding="utf-8")
    before = registry_path.read_bytes()
    add = subprocess.run(
        [
            sys.executable,
            "scripts/evidence_registry.py",
            "--registry",
            str(tmp_path / "inside" / ".." / "outside" / "registry.json"),
            "add",
            "--record",
            str(record_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert add.returncode == 2
    assert "canonical tracked registry" in add.stderr
    assert registry_path.read_bytes() == before


def test_seed_path_retention_matches_git_and_local_hash_facts() -> None:
    registry = load_registry(REGISTRY)
    audit = {row["id"]: row for row in audit_local_artifacts(registry, workspace_root=ROOT)}
    for record in registry["records"]:
        path = record["artifact"]["path"]
        if path is None:
            continue
        row = audit[record["id"]]
        assert row["actual"]["state"] == "present_hash_verified"
        assert row["retention_matches"] is True
        if record["retention"]["state"] == "tracked":
            assert row["git_state"] == "tracked"
        else:
            assert record["retention"]["state"] == "local_ignored"
            assert row["git_state"] == "ignored"


def test_local_audit_does_not_conflate_presence_with_git_tracking(tmp_path: Path) -> None:
    artifact = tmp_path / "compact" / "evidence.json"
    artifact.parent.mkdir()
    artifact.write_text("compact evidence", encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    registry = _seed_registry()
    record = _record("AR-EV-9021")
    record["artifact"].update(path="compact/evidence.json", sha256=digest)
    record["retention"] = {
        "state": "tracked",
        "recoverability": "fresh_clone",
        "tombstone_path": None,
    }
    record["local"] = {"state": "present_hash_verified", "observed_sha256": digest}
    registry["records"].append(record)
    row = audit_local_artifacts(registry, workspace_root=tmp_path)[-1]
    assert row["actual"]["state"] == "present_hash_verified"
    assert row["git_state"] == "unknown"
    assert row["retention_matches"] is False


def test_evidence_config_contains_only_compact_json_metadata() -> None:
    files = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "configs/evidence").iterdir())
    assert files == [
        "configs/evidence/registry.json",
        "configs/evidence/registry.schema.json",
    ]
    assert sum((ROOT / path).stat().st_size for path in files) < 64_000
