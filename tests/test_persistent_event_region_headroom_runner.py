from __future__ import annotations

import hashlib
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_persistent_event_region_headroom.py"


def test_launch_state_precedes_import_and_checks_bracket_compute() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    launch = source.index("LAUNCH_REPOSITORY_STATE = _repository_state()")
    check = "if _repository_state() != LAUNCH_REPOSITORY_STATE:"
    assert launch < source.index("from autorole")
    assert (
        source.index("if launch_status:")
        < source.index(check)
        < source.index("result = run_headroom_experiment(contract)")
        < source.rindex(check)
        < source.index("_exclusive_json(output, result)")
    )


def test_repository_state_capture_rejects_head_race(monkeypatch) -> None:
    repository_state = runpy.run_path(str(RUNNER))["_repository_state"]

    def completed(value: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, value, "")

    replies = iter((completed("a" * 40), completed(""), completed("b" * 40)))
    monkeypatch.setitem(
        repository_state.__globals__, "_git", lambda _command: next(replies),
    )
    with pytest.raises(RuntimeError, match="atomically capture"):
        repository_state()


def test_fake_actual_rechecks_state_around_compute(
    tmp_path: Path, monkeypatch,
) -> None:
    main = runpy.run_path(str(RUNNER))["main"]
    launch = ("a" * 40, "")
    events: list[str] = []
    published: list[dict[str, object]] = []
    contract = SimpleNamespace(
        contract_id="fake",
        output_json=str(tmp_path / "never-written.json"),
        require_actual_authority=lambda: None,
    )
    monkeypatch.setitem(main.__globals__, "load_contract", lambda _path: contract)
    monkeypatch.setitem(main.__globals__, "_require_one_thread", lambda: None)
    monkeypatch.setitem(main.__globals__, "LAUNCH_REPOSITORY_STATE", launch)
    monkeypatch.setitem(
        main.__globals__, "_repository_state",
        lambda: (events.append("state") or launch),
    )
    monkeypatch.setitem(
        main.__globals__, "run_headroom_experiment",
        lambda _contract: (
            events.append("compute") or {"admission": {"decision": "STOP"}}
        ),
    )
    monkeypatch.setitem(
        main.__globals__, "_exclusive_json",
        lambda _path, result: (
            events.append("publish"), published.append(result)
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(RUNNER), "--contract", "unused", "--execute-reviewed",
            "--reviewer-go", "GO:fake",
        ],
    )
    assert main() == 0
    assert events == ["state", "compute", "state", "publish"]
    provenance = published[0]["provenance"]
    assert isinstance(provenance, dict)
    assert provenance["commit"] == launch[0]
    assert provenance["worktree_status_sha256"] == hashlib.sha256(b"").hexdigest()
