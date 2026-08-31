import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_experiment_index", ROOT / "scripts/validate_experiment_index.py"
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
validate_index = MODULE.validate_index


def test_unified_experiment_index_is_complete_and_hash_bound():
    summary = validate_index(ROOT / "EXPERIMENT_INDEX.jsonl", expect_rows=207)
    assert summary["unique_ids"] == 207
    assert summary["unique_contract_ids"] == 162
    assert summary["unique_artifacts"] == 606
