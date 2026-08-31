from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_persistent_signed_paid_h3_headroom.py"


def _runner_module():
    spec = importlib.util.spec_from_file_location("signed_headroom_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_dry_run_is_read_only_and_single_thread(capsys) -> None:
    module = _runner_module()
    assert module.main(["--dry-run"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["scientific_run"] is False
    assert document["fresh_evaluation_present"] is False
    assert len(document["cases"]) == 8
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        assert os.environ[name] == "1"


def test_runner_pending_review_blocks_actual_before_output(tmp_path: Path) -> None:
    module = _runner_module()
    source = (
        ROOT / "configs/experiments/persistent_signed_paid_h3_headroom_train_v1.json"
    )
    document = json.loads(source.read_text(encoding="utf-8"))
    document["execution"]["review_status"] = "pending_independent_review"
    document["execution"]["scientific_run_authorized"] = False
    pending = tmp_path / "pending.json"
    pending.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(RuntimeError, match="review_status=go"):
        module.main(["--config", str(pending), "--run"])
    from autorole.experiment.persistent_signed_headroom_contract import (
        load_signed_headroom_contract,
    )

    contract = load_signed_headroom_contract(source)
    assert contract.execution.actual_authorized
    output = ROOT / contract.execution.retained_output_path
    assert not output.exists()
    assert not output.is_symlink()


def test_exclusive_writer_refuses_overwrite(tmp_path: Path) -> None:
    module = _runner_module()
    target = tmp_path / "result.json"
    module._exclusive_write(target, {"finite": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"finite": 1}
    with pytest.raises(FileExistsError):
        module._exclusive_write(target, {"finite": 2})
