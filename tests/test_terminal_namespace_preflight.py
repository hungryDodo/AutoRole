from __future__ import annotations

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
SCRIPT = ROOT / "scripts/check_terminal_namespace.py"
A_OPTIMAL = (
    ROOT
    / "configs/experiments/persistent_signed_public_a_optimal_kernel_train_v1.json"
)
PERIODIC = (
    ROOT
    / "configs/experiments/persistent_signed_periodic_kernel_pareto_train_v1.json"
)


def _run(contract_id: str, path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(PYTHON),
            str(SCRIPT),
            "--contract-id",
            contract_id,
            "--contract-path",
            str(path),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_indexed_a_optimal_namespace_is_terminal() -> None:
    result = _run("persistent_signed_public_a_optimal_kernel_train_v1", A_OPTIMAL)
    assert result.returncode != 0
    assert "terminal and consumed" in result.stderr
    assert "persistent-signed-public-a-optimal-kernel-screen-20260831" in result.stderr


def test_indexed_periodic_namespace_is_terminal() -> None:
    result = _run("persistent_signed_periodic_kernel_pareto_train_v1", PERIODIC)
    assert result.returncode != 0
    assert "terminal and consumed" in result.stderr
    assert "persistent-signed-periodic-kernel-pareto-screen-20260831" in result.stderr


def test_contract_identity_mismatch_fails_closed() -> None:
    result = _run("not-the-a-optimal-id", A_OPTIMAL)
    assert result.returncode != 0
    assert "contract ID mismatch" in result.stderr
