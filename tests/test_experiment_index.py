import importlib.util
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
    summary = validate_index(
        ROOT / "EXPERIMENT_INDEX.jsonl", expect_rows=491, require_local=True
    )
    assert summary["unique_ids"] == 491
    assert summary["unique_contract_ids"] == 431
    assert summary["unique_artifacts"] == 858
    assert summary["verified_local_artifacts"] == 858
    assert summary["missing_local_artifacts"] == 0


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


def test_retired_uwa_preserves_result_bytes_and_recoverable_config_identity() -> None:
    rows = [json.loads(line) for line in (ROOT / "EXPERIMENT_INDEX.jsonl").read_text().splitlines()]
    retired = [row for row in rows if row["id"].startswith("autorole-p1r-uwa-")]
    assert len(retired) == 2
    for row in retired:
        assert git_history_has_config(row["config"], row["config_sha256"])
        raw = ROOT / row["raw_result"]
        assert raw.is_file()
        assert MODULE._sha256(raw) == row["raw_result_sha256"]


def test_retired_chirpbox_rework_preserves_shared_code_and_historical_evidence() -> None:
    for relative in (
        "src/autorole/data/chirpbox_active_rework.py",
        "src/autorole/data/chirpbox_active_rework_experiment.py",
        "scripts/data/run_chirpbox_active_rework.py",
        "tests/test_chirpbox_active_rework.py",
    ):
        assert not (ROOT / relative).exists()
    from autorole.data.chirpbox_active_experiment import load_experiment_config

    config = load_experiment_config(ROOT / "configs/tasks/chirpbox_active_link_monitoring.yaml")
    assert "bounded_rework" not in config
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
