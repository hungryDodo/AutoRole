from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_persistent_signed_a_optimal_screen.py"
CONFIG = (
    ROOT
    / "configs/experiments/persistent_signed_public_a_optimal_kernel_train_v1.json"
)


def _module():
    spec = importlib.util.spec_from_file_location("a_optimal_runner_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _authorized_config(tmp_path: Path) -> Path:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update(
        {"screen_review_status": "go", "screen_authorized": True}
    )
    target = tmp_path / "go.json"
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def _pending_config(tmp_path: Path) -> Path:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"].update(
        {"screen_review_status": "pending", "screen_authorized": False}
    )
    target = tmp_path / "pending.json"
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def test_launch_state_is_captured_before_project_imports() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    launch = source.index("LAUNCH_REPOSITORY_STATE = _repository_state()")
    assert launch < source.index("from autorole")
    assert source.index("contract.require_screen_authority()") < source.index(
        "output = _safe_output"
    )


def test_dry_run_is_public_only_and_write_free() -> None:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    output = ROOT / document["execution"]["output_path"]
    assert output.is_file() and not output.is_symlink()
    retained_before = output.read_bytes()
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
    assert result["contract"]["screen_authorized"] is True
    assert len(result["cases"]) == 8
    assert all(
        not row["task_fault_link_resource_transport_materialized"]
        for row in result["cases"]
    )
    assert output.read_bytes() == retained_before


def test_pending_actual_stops_before_output_or_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _module()
    config = _pending_config(tmp_path)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    payload = config.read_bytes()
    state = (commit, "")
    monkeypatch.setattr(module, "LAUNCH_REPOSITORY_STATE", state)
    monkeypatch.setattr(module, "DEFAULT_CONFIG", config)
    monkeypatch.setattr(module, "_repository_state", lambda: state)
    monkeypatch.setattr(module, "_tracked_config_bytes", lambda _commit: payload)
    monkeypatch.setattr(module, "_capture_config_bytes", lambda _path: payload)

    def forbidden(*_args, **_kwargs):
        pytest.fail("pending A-optimal screen reached output or scientific compute")

    monkeypatch.setattr(module, "_safe_output", forbidden)
    monkeypatch.setattr(module, "run_a_optimal_screen", forbidden)
    with pytest.raises(RuntimeError, match="requires go/true"):
        module.main(["--config", str(config), "--run-screen"])


def test_fake_authorized_path_rechecks_state_config_and_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _module()
    config = _authorized_config(tmp_path)
    payload = config.read_bytes()
    launch = ("a" * 40, "")
    events: list[str] = []
    published: list[dict[str, object]] = []
    monkeypatch.setattr(module, "DEFAULT_CONFIG", config)
    monkeypatch.setattr(module, "LAUNCH_REPOSITORY_STATE", launch)
    monkeypatch.setattr(module, "_tracked_config_bytes", lambda _commit: payload)
    monkeypatch.setattr(
        module, "_repository_state", lambda: (events.append("state") or launch)
    )
    monkeypatch.setattr(module, "_safe_output", lambda _path: tmp_path / "result.json")
    monkeypatch.setattr(
        module,
        "run_a_optimal_screen",
        lambda _contract: (
            events.append("compute")
            or {"gate": {"decision": "STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM"}}
        ),
    )
    monkeypatch.setattr(
        module,
        "verify_periodic_lineage",
        lambda _contract: events.append("lineage"),
    )
    monkeypatch.setattr(
        module,
        "_exclusive_write",
        lambda _path, document: (
            events.append("publish"),
            published.append(document),
        ),
    )
    assert module.main(["--config", str(config), "--run-screen"]) == 0
    assert events == ["state", "compute", "state", "lineage", "state", "publish"]
    provenance = published[0]["provenance"]
    assert provenance["git_commit"] == launch[0]
    assert provenance["repository_state_verified_before_and_after_compute"] is True
    assert provenance["paid_dynamic_assignment_used"] is False
    assert provenance["learner_used"] is False
    assert provenance["hardware_used"] is False


def test_noncanonical_go_copy_cannot_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _module()
    config = _authorized_config(tmp_path)
    monkeypatch.setattr(
        module,
        "run_a_optimal_screen",
        lambda _contract: pytest.fail("noncanonical config reached compute"),
    )
    with pytest.raises(ValueError, match="canonical config path"):
        module.main(["--config", str(config), "--run-screen"])


def test_config_mutation_after_compute_stops_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _module()
    config = _authorized_config(tmp_path)
    original = config.read_bytes()
    captures = iter((original, original + b"\n"))
    launch = ("b" * 40, "")
    published = []
    monkeypatch.setattr(module, "DEFAULT_CONFIG", config)
    monkeypatch.setattr(module, "LAUNCH_REPOSITORY_STATE", launch)
    monkeypatch.setattr(module, "_repository_state", lambda: launch)
    monkeypatch.setattr(module, "_capture_config_bytes", lambda _path: next(captures))
    monkeypatch.setattr(module, "_tracked_config_bytes", lambda _commit: original)
    monkeypatch.setattr(module, "_safe_output", lambda _path: tmp_path / "result.json")
    monkeypatch.setattr(
        module,
        "run_a_optimal_screen",
        lambda _contract: {
            "gate": {"decision": "STOP_NO_PUBLIC_A_OPTIMAL_ACQUISITION_HEADROOM"}
        },
    )
    monkeypatch.setattr(
        module, "verify_periodic_lineage", lambda _contract: None
    )
    monkeypatch.setattr(
        module, "_exclusive_write", lambda *_args: published.append(True)
    )
    with pytest.raises(RuntimeError, match="config changed during screen"):
        module.main(["--config", str(config), "--run-screen"])
    assert not published


def test_retained_writer_is_strictly_exclusive(tmp_path: Path) -> None:
    module = _module()
    target = tmp_path / "result.json"
    module._exclusive_write(target, {"finite": 1.0})
    assert json.loads(target.read_text()) == {"finite": 1.0}
    with pytest.raises(FileExistsError):
        module._exclusive_write(target, {"finite": 2.0})
