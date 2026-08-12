"""RED/GREEN contract for the bounded executable N0 host resource screen."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.experiment.multistage_n0_structure_registry import EXACT_N0_ROSTER
from autorole.models.n0_resource_screen import (
    CONFIG_PATH,
    ScreenWorkload,
    _source_manifest,
    _summary,
    benchmark_candidate,
    build_dry_plan,
    load_screen_config,
    run_screen,
    static_candidate_profile,
)


ROOT = Path(__file__).resolve().parents[1]
IDS = tuple(f"{family}_{tier}" for family, tier, _shape, _count in EXACT_N0_ROSTER)


def test_config_is_exact_and_dry_plan_covers_the_frozen_roster() -> None:
    config = load_screen_config()
    plan = build_dry_plan()

    assert tuple(config["candidate_ids"]) == IDS
    assert plan["candidate_ids"] == list(IDS)
    assert plan["dry_run"] is True
    assert plan["execution_authorized"] is True
    assert plan["claims_denied"] == config["claims_denied"]
    assert len(plan["static_profiles"]) == 12
    assert all(row["current_n0_int8_exporter_registered"] is False for row in plan["static_profiles"])


def test_static_mac_accounting_distinguishes_mailbox_paths() -> None:
    gru = static_candidate_profile("gru_mlp_micro", mailbox_slots=6)
    tcn = static_candidate_profile("tcn_gru_micro", mailbox_slots=6)
    set_core = static_candidate_profile("set_message_gru_micro", mailbox_slots=6)

    assert gru["full_mailbox_affine_macs_per_node_step"] == gru["empty_mailbox_affine_macs_per_node_step"]
    assert tcn["full_mailbox_affine_macs_per_node_step"] > gru["full_mailbox_affine_macs_per_node_step"]
    assert set_core["full_mailbox_affine_macs_per_node_step"] > set_core["empty_mailbox_affine_macs_per_node_step"]
    empty_set = static_candidate_profile("set_message_gru_micro", mailbox_slots=0)
    assert empty_set["full_mailbox_affine_macs_per_node_step"] == empty_set["empty_mailbox_affine_macs_per_node_step"]
    assert set_core["mac_scope"] == "linear_conv_gru_and_attention_multiply_accumulates_only"


def test_cpu_smoke_benchmark_runs_real_forward_and_backward() -> None:
    workload = ScreenWorkload(
        seed=101, batch_size=1, node_count=2, mailbox_slots=2,
        sequence_steps=2, cpu_threads=1, warmup_sequences=0,
        inference_repeats=2, training_repeats=1, devices=("cpu",),
    )
    row = benchmark_candidate("gru_mlp_micro", "cpu", workload)

    assert row["candidate_id"] == "gru_mlp_micro"
    assert row["device"] == "cpu"
    assert row["exact_shared_parameter_count"] == 8019
    assert row["inference"]["median_sequence_us"] > 0
    assert row["forward_backward"]["median_sequence_us"] > 0
    assert len(row["output_sha256"]) == 64
    assert row["claim_scope"].startswith("host_fp32_exploratory")


def test_workload_rejects_bool_zero_and_duplicate_devices() -> None:
    valid = dict(
        seed=1, batch_size=1, node_count=1, mailbox_slots=0,
        sequence_steps=1, cpu_threads=1, warmup_sequences=0,
        inference_repeats=1, training_repeats=1, devices=("cpu",),
    )
    for key in ("seed", "batch_size", "node_count", "mailbox_slots"):
        bad = dict(valid); bad[key] = True
        with pytest.raises(ValueError):
            ScreenWorkload(**bad)
    with pytest.raises(ValueError):
        ScreenWorkload(**{**valid, "batch_size": 0})
    with pytest.raises(ValueError):
        ScreenWorkload(**{**valid, "devices": ("cpu", "cpu")})
    with pytest.raises(ValueError, match="signed 64-bit"):
        ScreenWorkload(**{**valid, "seed": 2**80})


def test_config_rejects_duplicate_or_changed_document(tmp_path: Path) -> None:
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    duplicate = raw.replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,')
    duplicate_path = tmp_path / CONFIG_PATH.name
    duplicate_path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError):
        load_screen_config(duplicate_path, require_canonical_path=False)

    changed = json.loads(raw)
    changed["workload"]["inference_repeats"] += 1
    changed_path = tmp_path / "changed.json"
    changed_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        load_screen_config(changed_path, require_canonical_path=False)


def test_cli_dry_run_is_write_free_and_rejects_output(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "profile_n0_candidates.py"),
        "--dry-run",
        "--out",
        str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)

    assert result.returncode == 2
    assert not output.exists()


def test_public_entrypoints_require_the_canonical_config_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.models.n0_resource_screen as screen

    with pytest.raises(TypeError):
        build_dry_plan({})  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        run_screen({})  # type: ignore[call-arg]

    def reject_loader() -> dict[str, object]:
        raise ValueError("canonical config unavailable")

    monkeypatch.setattr(screen, "load_screen_config", reject_loader)
    with pytest.raises(ValueError, match="canonical config unavailable"):
        build_dry_plan()
    with pytest.raises(ValueError, match="canonical config unavailable"):
        run_screen()


def test_nonfinite_clock_samples_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    workload = ScreenWorkload(
        seed=101, batch_size=1, node_count=1, mailbox_slots=0,
        sequence_steps=1, cpu_threads=1, warmup_sequences=0,
        inference_repeats=1, training_repeats=1, devices=("cpu",),
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        _summary([math.nan], workload)

    import autorole.models.n0_resource_screen as screen

    monkeypatch.setattr(screen.time, "perf_counter_ns", lambda: math.nan)
    with pytest.raises(RuntimeError, match="non-finite"):
        benchmark_candidate("gru_mlp_micro", "cpu", workload)


def test_source_closure_contains_transitive_model_and_registry_dependencies() -> None:
    paths = {row["path"] for row in _source_manifest()}

    assert "src/autorole/models/cell.py" in paths
    assert "src/autorole/experiment/multistage_nas_marl_contract.py" in paths
    assert "scripts/profile_n0_candidates.py" in paths


def test_run_rejects_source_drift_after_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.models.n0_resource_screen as screen

    manifests = iter([
        [{"path": "before", "size_bytes": 1, "sha256": "0" * 64}],
        [{"path": "after", "size_bytes": 1, "sha256": "1" * 64}],
    ])
    monkeypatch.setattr(screen, "_source_manifest", lambda: next(manifests))
    monkeypatch.setattr(screen, "_environment", lambda: {"test": True})
    monkeypatch.setattr(
        screen,
        "benchmark_candidate",
        lambda candidate, device, workload: {"candidate_id": candidate, "device": device},
    )

    with pytest.raises(RuntimeError, match="source closure changed"):
        run_screen()


def test_cli_rejects_symlinked_output_root_before_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = ROOT / "scripts" / "profile_n0_candidates.py"
    spec = importlib.util.spec_from_file_location("n0_profile_cli_test", script)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    fake_root = tmp_path / "project"
    outside = tmp_path / "outside"
    (fake_root / "runs" / "n0").mkdir(parents=True)
    outside.mkdir()
    (fake_root / "runs" / "n0" / "_exploratory").symlink_to(outside, target_is_directory=True)
    target = fake_root / "runs" / "n0" / "_exploratory" / "escaped.json"
    called = False

    def forbidden_screen() -> dict[str, object]:
        nonlocal called
        called = True
        raise AssertionError("screen must not run before output-path validation")

    monkeypatch.setattr(cli, "ROOT", fake_root)
    monkeypatch.setattr(cli, "OUTPUT_ROOT", fake_root / "runs" / "n0" / "_exploratory")
    monkeypatch.setattr(cli, "run_screen", forbidden_screen)
    monkeypatch.setattr(sys, "argv", [str(script), "--out", str(target)])

    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert called is False
    assert not (outside / "escaped.json").exists()
