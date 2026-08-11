from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CURRENT_TREE_PLAN = (
    ROOT / "configs/experiments/uci_ps1_reconstruction_soft_ranking_dry_plan_v1.yaml"
)
CURRENT_TREE_PLAN_SHA256 = (
    "6d23f5f69996b0b02c826a7698ff06c44c44a977a6b5a3f7de2640b796205f7e"
)
CURRENT_TREE_PLAN_CANONICAL_SHA256 = (
    "785555c76b9d23a7f9b6781aea60767d7c02d998462387f06bddc9c87c47f188"
)
HISTORICAL_CONTRACT = (
    ROOT / "configs/experiments/uci_ps1_reconstruction_soft_ranking_v2.yaml"
)
HISTORICAL_CONTRACT_SHA256 = (
    "a01865025dd563e9ce52e882323711cf6a01d78e6737ac89f6ac0094d7a1dfd7"
)


def test_soft_ranking_cli_dry_run_is_write_free(tmp_path: Path) -> None:
    assert hashlib.sha256(CURRENT_TREE_PLAN.read_bytes()).hexdigest() == (
        CURRENT_TREE_PLAN_SHA256
    )
    output = tmp_path / "soft.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/probe_reconstruction_soft_ranking.py"),
            "--device",
            "cpu",
            "--out",
            str(output),
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["schema"] == "autorole.reconstruction-soft-ranking-dry-plan"
    assert payload["contract_sha256"] == CURRENT_TREE_PLAN_SHA256
    assert (
        payload["contract_canonical_sha256"]
        == CURRENT_TREE_PLAN_CANONICAL_SHA256
    )
    assert payload["pair_count"] == 80
    assert payload["execute_authorized"] is False
    assert payload["held_out_test_consulted"] is False
    assert not any(payload["access"].values())
    assert payload["historical_experiment"]["historical_result_status"] == "retained_negative"
    assert (
        payload["historical_experiment"]["current_tree_reuse_status"]
        == "invalid_source_lineage"
    )
    assert not output.exists()


def test_current_tree_soft_ranking_plan_does_not_open_declared_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location(
        "soft_ranking_cli_data_free", ROOT / "scripts/probe_reconstruction_soft_ranking.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def forbidden(*args, **kwargs):
        raise AssertionError("dry plan opened an experiment artifact")

    for name in (
        "processed_fingerprint",
        "load_energy_cost_profile",
        "load_sensor_graph",
        "validate_reconstruction_ctde_parent",
        "validate_runtime_forward_parity",
    ):
        monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(module.torch, "load", forbidden)
    monkeypatch.chdir(ROOT)
    output = tmp_path / "must_not_exist.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe_reconstruction_soft_ranking.py",
            "--device",
            "cpu",
            "--out",
            str(output),
            "--dry-run",
        ],
    )
    module.main()
    payload = json.loads(capsys.readouterr().out)
    assert not any(payload["access"].values())
    assert not output.exists()


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("data", "processed_fingerprint"),
        ("parent", "sha256"),
        ("resource", "profile_sha256"),
        (None, "unexpected"),
    ],
)
def test_current_tree_plan_rejects_semantic_or_schema_tampering(
    tmp_path: Path, section: str | None, field: str
) -> None:
    contract = yaml.safe_load(CURRENT_TREE_PLAN.read_text())
    if section is None:
        contract[field] = "not-allowed"
    else:
        contract[section][field] = "0" * 64
    tampered = tmp_path / f"tampered_{section}_{field}.yaml"
    tampered.write_text(yaml.safe_dump(contract, sort_keys=False))
    output = tmp_path / "tampered.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/probe_reconstruction_soft_ranking.py"),
            "--contract",
            str(tampered),
            "--device",
            "cpu",
            "--out",
            str(output),
            "--dry-run",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "contract" in completed.stderr
    assert not output.exists()


def test_historical_soft_ranking_contract_remains_immutable_and_stale(tmp_path: Path) -> None:
    assert hashlib.sha256(HISTORICAL_CONTRACT.read_bytes()).hexdigest() == (
        HISTORICAL_CONTRACT_SHA256
    )
    output = tmp_path / "historical.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/probe_reconstruction_soft_ranking.py"),
            "--contract",
            str(HISTORICAL_CONTRACT),
            "--device",
            "cpu",
            "--out",
            str(output),
            "--dry-run",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "soft-ranking lineage source changed" in completed.stderr
    assert not output.exists()


def test_current_tree_soft_ranking_plan_cannot_execute(tmp_path: Path) -> None:
    output = tmp_path / "forbidden.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/probe_reconstruction_soft_ranking.py"),
            "--device",
            "cpu",
            "--out",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "current-tree plan is dry-run only" in completed.stderr
    assert not output.exists()
