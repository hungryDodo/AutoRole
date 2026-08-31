from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_persistent_signed_spatial_sketch_tune.py"
CONFIG = ROOT / "configs/experiments/persistent_signed_step_end_spatial_sketch_train_v1.json"


def _module():
    spec = importlib.util.spec_from_file_location("spatial_tune_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _go_config(tmp_path: Path) -> Path:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"]["tune_screen_review_status"] = "go"
    document["execution"]["tune_screen_authorized"] = True
    target = tmp_path / "go.json"
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def _pending_config(tmp_path: Path) -> Path:
    document = json.loads(CONFIG.read_text(encoding="utf-8"))
    document["execution"]["tune_screen_review_status"] = "pending_independent_review"
    document["execution"]["tune_screen_authorized"] = False
    target = tmp_path / "pending.json"
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def test_launch_state_is_captured_before_project_imports() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    launch = source.index("LAUNCH_REPOSITORY_STATE = _repository_state()")
    assert launch < source.index("from autorole")
    assert source.index("contract.require_tune_screen_authority()") < source.index(
        "output = _safe_output"
    )


def test_dry_run_is_topology_only_write_free_and_keeps_downstream_closed(
    capsys, monkeypatch,
) -> None:
    module = _module()
    runtime = module.dry_run_spatial_readiness.__globals__
    for name in (
        "generate_signed_multi_event_tape",
        "generate_persistent_fault_tape",
        "generate_persistent_link_availability_tape",
        "generate_persistent_resource_tape",
    ):
        monkeypatch.setitem(
            runtime,
            name,
            lambda *args, _name=name, **kwargs: pytest.fail(
                f"dry-run materialized {_name}"
            ),
        )
    assert module.main(["--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scientific_run"] is False
    assert result["writes_output"] is False
    assert len(result["cases"]) == 10
    assert all(
        not row["task_fault_link_resource_transport_materialized"]
        for row in result["cases"]
    )
    assert not result["learner"] and not result["fresh_evaluation"]
    assert not result["hardware"]


def test_pending_actual_stops_before_output_or_compute(
    tmp_path: Path, monkeypatch,
) -> None:
    module = _module()
    config = _pending_config(tmp_path)
    launch = ("c" * 40, "")
    monkeypatch.setattr(module, "DEFAULT_CONFIG", config)
    monkeypatch.setattr(module, "LAUNCH_REPOSITORY_STATE", launch)
    monkeypatch.setattr(module, "_repository_state", lambda: launch)
    monkeypatch.setattr(
        module, "_tracked_config_bytes", lambda _commit: config.read_bytes()
    )
    monkeypatch.setattr(
        module,
        "_safe_output",
        lambda _path: pytest.fail("pending tune reached output handling"),
    )
    monkeypatch.setattr(
        module,
        "run_direct_tune_screen",
        lambda _contract: pytest.fail("pending tune reached scientific compute"),
    )
    with pytest.raises(RuntimeError, match="tune-screen GO"):
        module.main(["--config", str(config), "--run-tune"])


def test_fake_authorized_path_rechecks_clean_state_around_compute(
    tmp_path: Path, monkeypatch,
) -> None:
    module = _module()
    config = _go_config(tmp_path)
    monkeypatch.setattr(module, "DEFAULT_CONFIG", config)
    launch = ("a" * 40, "")
    events: list[str] = []
    published: list[dict[str, object]] = []
    monkeypatch.setattr(module, "LAUNCH_REPOSITORY_STATE", launch)
    monkeypatch.setattr(
        module, "_tracked_config_bytes", lambda _commit: config.read_bytes()
    )
    monkeypatch.setattr(
        module, "_repository_state", lambda: (events.append("state") or launch)
    )
    monkeypatch.setattr(module, "_safe_output", lambda _path: tmp_path / "result.json")
    monkeypatch.setattr(
        module,
        "run_direct_tune_screen",
        lambda _contract: (
            events.append("compute")
            or {"gate": {"decision": "STOP_NO_DIRECT_SPATIAL_HEADROOM"}}
        ),
    )
    monkeypatch.setattr(
        module,
        "_exclusive_write",
        lambda _path, document: (
            events.append("publish"), published.append(document)
        ),
    )
    assert module.main(["--config", str(config), "--run-tune"]) == 0
    assert events == ["state", "compute", "state", "state", "publish"]
    provenance = published[0]["provenance"]
    assert provenance["git_commit"] == launch[0]
    assert provenance["admission_opened"] is False
    assert provenance["hardware_used"] is False


def test_noncanonical_go_copy_cannot_execute(
    tmp_path: Path, monkeypatch,
) -> None:
    module = _module()
    config = _go_config(tmp_path)
    monkeypatch.setattr(
        module,
        "run_direct_tune_screen",
        lambda _contract: pytest.fail("noncanonical config reached compute"),
    )
    with pytest.raises(ValueError, match="canonical repository config path"):
        module.main(["--config", str(config), "--run-tune"])


def test_config_mutation_after_compute_stops_before_publication(
    tmp_path: Path, monkeypatch,
) -> None:
    module = _module()
    config = _go_config(tmp_path)
    original = config.read_bytes()
    mutated = original + b"\n"
    captures = iter((original, mutated))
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
        "run_direct_tune_screen",
        lambda _contract: {"gate": {"decision": "STOP_NO_DIRECT_SPATIAL_HEADROOM"}},
    )
    monkeypatch.setattr(
        module, "_exclusive_write", lambda *_args: published.append(True)
    )
    with pytest.raises(RuntimeError, match="config changed during tune"):
        module.main(["--config", str(config), "--run-tune"])
    assert not published


def test_exclusive_writer_refuses_overwrite(tmp_path: Path) -> None:
    module = _module()
    target = tmp_path / "result.json"
    module._exclusive_write(target, {"finite": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"finite": 1}
    with pytest.raises(FileExistsError):
        module._exclusive_write(target, {"finite": 2})
