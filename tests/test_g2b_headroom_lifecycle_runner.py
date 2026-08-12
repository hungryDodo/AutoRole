"""Dry-plan/source-closure attacks for the unauthorized G2b lifecycle."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.experiment.g2b_headroom_lifecycle import (
    build_headroom_dry_plan,
    execute_headroom_preflight,
    validate_headroom_dry_plan,
)


ROOT = Path(__file__).resolve().parents[1]


def test_dry_plan_is_exact_source_closed_and_unauthorized() -> None:
    first = build_headroom_dry_plan()
    second = build_headroom_dry_plan()
    assert first == second
    assert first["execute_authorized"] is False
    assert first["ready_to_execute"] is False
    assert first["result_artifact"] is None
    assert first["approval_artifact"] is None
    assert first["expected_episode_count"] == 96
    assert first["reference_ids"] == [
        "fixed_budget_static_h1_p24", "fixed_budget_static_h1_p34"
    ]
    assert first["candidate_id"] == "causal_ack_mask_ewma_h1"
    assert "compute_cycles_unresolved" in first["execution_blockers"]
    assert len(first["source_closure"]) >= 10
    assert all(row["matches"] for row in first["source_closure"])
    validate_headroom_dry_plan(first)


@pytest.mark.parametrize(
    "attack",
    (
        lambda p: p.update(execute_authorized=True),
        lambda p: p.update(result_artifact="runs/forged.json"),
        lambda p: p.update(reference_ids=["fixed_budget_static_h1_p24"]),
        lambda p: p["gate"].update(pass_rule="any_conjunct"),
        lambda p: p["source_closure"][0].update(sha256="0" * 64),
        lambda p: p.update(expected_episode_count=95),
    ),
)
def test_plan_result_reference_metric_schedule_and_source_attacks_fail(attack) -> None:
    plan = deepcopy(build_headroom_dry_plan())
    attack(plan)
    with pytest.raises(ValueError):
        validate_headroom_dry_plan(plan)


def test_execution_is_rejected_before_any_runner_or_result_path() -> None:
    with pytest.raises(PermissionError, match="unauthorized"):
        execute_headroom_preflight()


def test_actual_source_byte_drift_fails_closure(monkeypatch) -> None:
    original = Path.read_bytes
    target = (ROOT / "src/autorole/experiment/g2b_headroom_core.py").resolve()

    def attacked(path: Path) -> bytes:
        raw = original(path)
        return raw + b"\n" if path.resolve() == target else raw

    monkeypatch.setattr(Path, "read_bytes", attacked)
    with pytest.raises(ValueError, match="source closure mismatch"):
        build_headroom_dry_plan()


def test_cli_is_deterministic_write_free_and_does_not_import_simulator(monkeypatch) -> None:
    before = subprocess.run(
        ["git", "status", "--porcelain=v2", "--untracked-files=all"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    command = [sys.executable, "scripts/g2b_headroom_runner_validate.py"]
    first = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    second = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert report["execute_authorized"] is False
    assert report["ready_to_execute"] is False
    assert report["simulator_imported"] is False
    after = subprocess.run(
        ["git", "status", "--porcelain=v2", "--untracked-files=all"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    assert after == before
