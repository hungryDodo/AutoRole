from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_persistent_signed_kernel_filter_tune.py"
CONFIG = ROOT / "configs/experiments/persistent_signed_causal_kernel_filter_train_v1.json"


def _module():
    spec = importlib.util.spec_from_file_location("kernel_filter_runner_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dry_run_is_topology_only_and_write_free() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    output = ROOT / config["execution"]["tune_output_path"]
    assert not output.is_symlink()
    before = None
    if output.exists():
        before = (
            output.stat().st_size,
            output.stat().st_mtime_ns,
            hashlib.sha256(output.read_bytes()).hexdigest(),
        )
    process = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(SCRIPT), "--dry-run"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["scientific_run"] is False
    assert result["writes_output"] is False
    assert len(result["cases"]) == 10
    assert all(
        row["task_fault_link_resource_transport_materialized"] is False
        for row in result["cases"]
    )
    assert output == ROOT / result["contract"]["execution"]["tune_output_path"]
    assert not output.is_symlink()
    after = None
    if output.exists():
        after = (
            output.stat().st_size,
            output.stat().st_mtime_ns,
            hashlib.sha256(output.read_bytes()).hexdigest(),
        )
    assert after == before


def test_pending_actual_stops_before_output_or_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _module()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update({
        "tune_review_status": "pending",
        "tune_authorized": False,
    })
    payload = json.dumps(document).encode("utf-8")
    state = (commit, "")
    monkeypatch.setattr(module, "LAUNCH_REPOSITORY_STATE", state)
    monkeypatch.setattr(module, "_repository_state", lambda: state)
    monkeypatch.setattr(module, "_tracked_config_bytes", lambda _commit: payload)
    monkeypatch.setattr(module, "_capture_config_bytes", lambda _path: payload)

    def forbidden(*_args, **_kwargs):
        pytest.fail("pending runner reached output handling or scientific compute")

    monkeypatch.setattr(module, "_safe_output", forbidden)
    monkeypatch.setattr(module, "run_kernel_filter_tune", forbidden)
    with pytest.raises(RuntimeError, match="requires go/true"):
        module.main(["--run-tune"])


def test_retained_writer_is_strictly_exclusive(tmp_path: Path) -> None:
    module = _module()
    target = tmp_path / "result.json"
    module._exclusive_write(target, {"finite": 1.0})
    assert json.loads(target.read_text()) == {"finite": 1.0}
    with pytest.raises(FileExistsError):
        module._exclusive_write(target, {"finite": 2.0})
