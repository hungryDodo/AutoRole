import importlib.util
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_experiment_index", ROOT / "scripts/evidence/validate_experiment_index.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
validate_index = MODULE.validate_index
git_history_has_config = MODULE._git_history_has_config

def test_experiment_index_is_the_single_compact_hash_bound_ledger() -> None:
    index = ROOT / "EXPERIMENT_INDEX.jsonl"
    # Freeze the established prefix while validating every appended artifact.
    # A growing evidence index must not require discarding newer experiments.
    prefix = b"".join(index.read_bytes().splitlines(keepends=True)[:576])
    assert hashlib.sha256(prefix).hexdigest() == "efb810e34e615365d3eb8b2770e94fe19a9214c9f214f611a35685513a9c1ee9"
    summary = validate_index(index, require_local=True)
    assert summary["unique_ids"] >= 576
    assert summary["unique_contract_ids"] >= 442
    assert summary["unique_artifacts"] >= 2636
    assert summary["verified_local_artifacts"] == summary["unique_artifacts"]
    assert summary["missing_local_artifacts"] == 0

def test_sensor_affine_host_boundary_is_not_physical_role_or_export_evidence() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-sensor-affine-q7-host-boundary-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["schema"] == "autorole.sensor_affine_q7_host_boundary.v1"
    assert result["validation"]["returncode"] == 0
    assert result["numeric_goldens"]["total_compared_int8_values"] == 15516
    assert result["numeric_goldens"]["mismatch_count"] == 0
    assert result["numeric_goldens"]["discovered_pre_fix_failure"]["mismatches"] == 4
    assert result["driver_cases"]["affine_temp_without_channel_unit_mapping"] == "compile_rejected"
    boundary = result["measurement_boundary"]
    assert boundary["host_cpp_and_numpy_only"]
    assert not any(value for key, value in boundary.items() if key != "host_cpp_and_numpy_only")

def test_shared_input_review_is_not_a_physical_or_whole_actor_causality_claim() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["id"] == "autorole-p1r-shared-input-causal-cut-audit-v1-20261020")
    path = ROOT / row["raw_result"]
    assert MODULE._sha256(path) == row["raw_result_sha256"]
    result = json.loads(path.read_bytes())
    assert result["tests"]["passed"] == 17
    assert result["tests"]["new_parameterized_multinode_cases"] == 3
    assert not any(result["boundaries"].values())
    assert len(result["observations"]) == 3
    source = next(s for s in result["provenance"]["source_files"] if s["path"] == "tests/test_data_types.py")
    assert MODULE._sha256(ROOT / source["path"]) == source["sha256"] or git_history_has_config(source["path"], source["sha256"])

def test_experiment_index_does_not_embed_retired_governance_payloads() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows
    assert all("legacy" not in row and "original_config" not in row for row in rows)
    assert all(
        artifact["path"].split("/", 1)[0]
        in {".researchops", "artifacts", "data", "outputs", "runs"}
        for row in rows
        for artifact in row["artifacts"]
    )

def test_changed_source_register_preserves_historical_config_identity() -> None:
    assert git_history_has_config(
        "configs/datasets/sources.yaml",
        "987675cbb756f3c8f8f40478392febc83dd573a43cf17186d53619f1e5e080e1",
    )
    assert not git_history_has_config("configs/datasets/sources.yaml", "0" * 64)
    assert not git_history_has_config("Makefile", "987675cbb756f3c8f8f40478392febc83dd573a43cf17186d53619f1e5e080e1")

def test_retired_uwa_preserves_result_bytes_and_recoverable_config_identity() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retired = [row for row in rows if row["id"].startswith("autorole-p1r-uwa-")]
    assert len(retired) == 2
    for row in retired:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.is_file()
        assert MODULE._sha256(raw) == row["raw_result_sha256"]
def test_retired_chirpbox_rework_preserves_historical_evidence_without_importing_retired_code() -> None:
    for relative in (
        "src/autorole/data/chirpbox.py",
        "src/autorole/data/chirpbox_active_experiment.py",
        "src/autorole/data/chirpbox_active_factorial.py",
        "src/autorole/data/chirpbox_active_monitoring.py",
        "scripts/data/run_chirpbox_active_monitoring.py",
    ):
        assert not (ROOT / relative).exists()
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retained = [row for row in rows if row["id"].startswith("autorole-p1r-chirpbox-")]
    assert len(retained) == 2
    assert retained[-1]["status"] == "CLOSE_CHIRPBOX_K4_CURRENT_MATRIX_REWORK_AND_PIVOT"
    for row in retained:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.stat().st_size == next(
            item["size_bytes"] for item in row["artifacts"] if item["path"] == row["raw_result"]
        )
        assert MODULE._sha256(raw) == row["raw_result_sha256"]
