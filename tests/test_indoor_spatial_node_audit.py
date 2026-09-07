import numpy as np
import pytest

from autorole.data.indoor_spatial_node_audit import audit_field, constant_runs


def test_constant_runs_use_observed_elapsed_time_and_include_last_run() -> None:
    result = constant_runs(np.asarray([1, 1, 1, 2, 2, 3, 3, 3, 3]), period_seconds=10)
    assert result["run_count"] == 3
    assert result["longest_samples"] == 4
    assert result["longest_elapsed_seconds"] == 30
    assert result["unchanged_transition_fraction"] == pytest.approx(6 / 8)
    assert constant_runs(np.ones(10), period_seconds=10)["longest_elapsed_seconds"] == 90


def test_partial_blocks_and_total_variance_decomposition() -> None:
    values = np.asarray([[0, 2, 4], [2, 3, 7], [6, 4, 3], [8, 8, 9], [11, 9, 7]], dtype=float)
    result = audit_field(values, period_seconds=10, block_steps=2, lags=[1, 2])
    assert result["block_counts"] == [2, 2, 1]
    for node, row in enumerate(result["nodes"]):
        others = np.delete(values, node, axis=1).mean(axis=1)
        residual = values[:, node] - others
        assert row["peer_residual_mean"] == pytest.approx(residual.mean())
        assert row["peer_residual_variance"] == pytest.approx(residual.var())
        assert row["within_block_variance"] + row["between_block_variance"] == pytest.approx(residual.var())
        assert row["increments"]["2"]["count"] == 3


def test_flat_nodes_have_defined_zero_variance_and_no_fake_correlation() -> None:
    result = audit_field(np.ones((5, 3)), period_seconds=10, block_steps=2, lags=[1])
    for row in result["nodes"]:
        assert row["peer_residual_variance"] == 0
        assert row["increments"]["1"]["rms"] == 0
        assert row["peer_correlation"] is None
        assert row["increments"]["1"]["peer_correlation"] is None


def test_audit_is_node_permutation_equivariant_and_rejects_missing_values() -> None:
    values = np.random.default_rng(4).normal(size=(20, 4))
    first = audit_field(values, period_seconds=10, block_steps=6, lags=[1, 3])
    second = audit_field(values[:, ::-1], period_seconds=10, block_steps=6, lags=[1, 3])
    for one, two in zip(first["nodes"], second["nodes"][::-1]):
        assert one["peer_residual_variance"] == pytest.approx(two["peer_residual_variance"])
    values[0, 0] = np.nan
    with pytest.raises(ValueError):
        audit_field(values, period_seconds=10, block_steps=6, lags=[1])


def test_dry_run_never_opens_campaign_or_changes_retained_result(monkeypatch, capsys) -> None:
    import importlib.util
    from pathlib import Path
    import sys
    from autorole.data import indoor_spatial_patterns_loader

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/data/run_indoor_spatial_node_audit.py"
    spec = importlib.util.spec_from_file_location("node_audit_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run opened a source campaign")
    monkeypatch.setattr(indoor_spatial_patterns_loader, "load_development_campaign", forbidden)
    monkeypatch.setattr(sys, "argv", [str(script)])
    output = root / "outputs/p1r_indoor/indoor_spatial_node_audit_v1.json"
    before = output.read_bytes() if output.exists() else None
    assert module.main() == 0
    assert (output.read_bytes() if output.exists() else None) == before
    assert '"opens_source": false' in capsys.readouterr().out
