from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
import os
import stat
import subprocess
from types import SimpleNamespace

import pytest

from autorole.utils.provenance import (
    file_evidence,
    repository_state,
    sha256_path,
    source_snapshot,
    verify_file_evidence,
    write_exclusive_json,
)


@pytest.mark.parametrize("consumer", [
    "src/autorole/data/room_climate.py",
    "src/autorole/data/exathlon.py",
    "scripts/data/run_beijing_pm25_active_access_factorial.py",
    "scripts/data/run_intel_structured_receiver_posterior.py",
    "scripts/data/run_p1r_flocklab_belief_margin.py",
])
def test_file_hash_consumers_reuse_the_shared_implementation(consumer: str) -> None:
    path = Path(__file__).resolve().parents[1] / consumer
    if consumer.startswith("src/"):
        module_name = consumer.removeprefix("src/").removesuffix(".py").replace("/", ".")
        module = importlib.import_module(module_name)
    else:
        spec = importlib.util.spec_from_file_location(f"cleanup_hash_{path.stem}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    assert module._sha256 is sha256_path


@pytest.mark.parametrize("payload", [b"", b"source bytes\x00\xff", b"x" * (2 * 1024 * 1024 + 7)])
def test_shared_file_hash_streaming_boundaries(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "source.bin"
    path.write_bytes(payload)
    link = tmp_path / "source-link.bin"
    link.symlink_to(path)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_path(path) == sha256_path(str(path)) == sha256_path(link) == expected
    with pytest.raises(FileNotFoundError):
        sha256_path(tmp_path / "missing.bin")


def test_file_evidence_detects_content_changes(tmp_path: Path) -> None:
    artifact = tmp_path / "image.hex"
    artifact.write_bytes(b"first")
    evidence = file_evidence(
        artifact, purpose="flashable_intel_hex", reproducible=True
    )

    assert verify_file_evidence(evidence) == artifact.resolve()
    artifact.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256 changed"):
        verify_file_evidence(evidence)


def test_source_snapshot_binds_names_and_contents(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    source = root / "source"
    source.mkdir(parents=True)
    (source / "one.cpp").write_text("one\n", encoding="utf-8")
    first = source_snapshot(root, ["source"])

    (source / "one.cpp").write_text("two\n", encoding="utf-8")
    second = source_snapshot(root, ["source"])

    assert first["file_count"] == 1
    assert first["sha256"] != second["sha256"]


def test_exclusive_json_preserves_existing_files_and_dangling_symlinks(tmp_path: Path) -> None:
    existing = tmp_path / "existing.json"
    existing.write_text("original", encoding="utf-8")
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "missing")
    for path in (existing, dangling):
        with pytest.raises(FileExistsError):
            write_exclusive_json(path, {"new": True})
    assert existing.read_text(encoding="utf-8") == "original"
    assert dangling.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_exclusive_json_private_sorted_bytes_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "nested" / "result.json"
    write_exclusive_json(path, {"z": 1, "a": True})
    assert path.read_bytes() == b'{\n  "a": true,\n  "z": 1\n}\n'
    assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0
    invalid = tmp_path / "invalid.json"
    with pytest.raises(ValueError):
        write_exclusive_json(invalid, {"value": float("nan")})
    assert not invalid.exists()

    def fail_fsync(_fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    incomplete = tmp_path / "incomplete.json"
    with pytest.raises(OSError, match="fsync failed"):
        write_exclusive_json(incomplete, {"value": 1})
    assert not incomplete.exists()


def test_repository_state_preserves_raw_status_and_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        output = "abc123\n" if command[1] == "rev-parse" else " M tracked\n?? untracked\n"
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(subprocess, "run", run)
    assert repository_state(tmp_path) == ("abc123", " M tracked\n?? untracked\n")
    assert calls == [
        (["git", "rev-parse", "HEAD"], {"cwd": tmp_path, "check": True, "capture_output": True, "text": True}),
        (["git", "status", "--porcelain=v1", "--untracked-files=all"], {"cwd": tmp_path, "check": True, "capture_output": True, "text": True}),
    ]

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        repository_state(tmp_path)


@pytest.mark.parametrize("script", [
    "run_batadal_all_scada_modality_capacity_rootcause.py",
    "run_batadal_all_scada_temporal_accumulation_rootcause.py",
    "run_batadal_pressure_suitability.py",
    "run_batadal_tail_calibrated_fusion_rootcause.py",
    "run_epa_aqs_pm25_exact_conflict_slots.py",
    "run_epa_aqs_pm25_task_conflict_slots.py",
])
def test_private_fsync_writers_delegate_without_touching_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str,
) -> None:
    import autorole.utils.provenance as provenance

    source = Path(__file__).resolve().parents[1] / "scripts/data" / script
    spec = importlib.util.spec_from_file_location(f"cleanup_writer_{source.stem}", source)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    output, payload = tmp_path / "absent" / "result.json", {"a": True}
    calls = []

    def shared(path, value):
        calls.append((path, value))

    monkeypatch.setattr(provenance, "write_exclusive_json", shared)
    runner._exclusive_json(output, payload)
    assert calls == [(output, payload)]
    assert not output.parent.exists()


@pytest.mark.parametrize("suffix,module,load,run", [
    ("event_profile", "event_profile", "load_event_profile_config", "run_event_profile"),
    ("two_stage", "two_stage", "load_two_stage_config", "run_two_stage_experiment"),
    ("priority_access", "priority_access_experiment", "load_priority_access_config", "run_priority_access_experiment"),
    ("sentinel_factorial", "sentinel_factorial", "load_sentinel_factorial_config", "run_sentinel_factorial"),
    ("qualifier_sensitivity", "qualifier_sensitivity", "load_qualifier_sensitivity_config", "run_qualifier_sensitivity"),
    ("opportunity", "opportunity", "load_opportunity_config", "run_opportunity_experiment"),
    ("native_recovery", "native_recovery", "load_native_recovery_config", "run_native_recovery_experiment"),
    ("causal_acquisition", "causal_acquisition", "load_causal_acquisition_config", None),
])
def test_shared_helpers_leave_runner_actual_preflight_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    suffix: str, module: str, load: str, run: str | None,
) -> None:
    """Reach the compute boundary with synthetic files, never execute an experiment."""
    script = Path(__file__).resolve().parents[1] / "scripts/data" / f"run_epa_aqs_pm25_{suffix}.py"
    spec = importlib.util.spec_from_file_location(f"cleanup_runner_{suffix}", script)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    implementation = importlib.import_module(f"autorole.data.epa_aqs_pm25_{module}")
    config_path, parent = tmp_path / "config.yaml", tmp_path / "parent.json"
    config_path.write_text("synthetic fixture\n", encoding="utf-8")
    parent.write_text("{}\n", encoding="utf-8")
    config = {
        "output_json": "outputs/never-created.json", "parents": {"p": {"path": parent.name, "result": parent.name}},
        "source": {"parent_profile": parent.name, "parent_result": parent.name},
        "parent": {"result": parent.name},
        "boundaries": {"maximum_single_thread_wall_seconds": 1, "maximum_peak_rss_bytes": 1024},
    }
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_repository_state", lambda: ("head", ""))
    monkeypatch.setattr(implementation, "DEFAULT_CONFIG", config_path)
    monkeypatch.setattr(implementation, load, lambda _: config)
    if suffix == "causal_acquisition":
        monkeypatch.setattr(implementation, "PROFILE", parent)
        monkeypatch.setattr(implementation, "SENTINEL_PARENT", parent)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    checked = []

    def ignored(command, **kwargs):
        checked.append(command)
        return SimpleNamespace(returncode=0)

    class ComputeBoundaryReached(Exception):
        pass

    def stop_before_compute(**kwargs):
        raise ComputeBoundaryReached

    monkeypatch.setattr(runner.subprocess, "run", ignored)
    if run is None:
        monkeypatch.setattr(runner, "_run_child", stop_before_compute)
    else:
        monkeypatch.setattr(implementation, run, stop_before_compute)
    with pytest.raises(ComputeBoundaryReached):
        runner.main(["--actual", "--config", str(config_path), "--data-root", str(tmp_path / "absent")])
    assert checked == [["git", "check-ignore", "-q", str(tmp_path / config["output_json"])]]
    assert runner._exclusive_json is write_exclusive_json
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("script", [
    "run_uk_air_london_pm25_event_value.py",
    "run_uk_air_london_pm25_context_transfer.py",
    "run_indoor_spatial_active_role_development.py",
    "run_indoor_spatial_patterns_development.py",
    "run_indoor_spatial_priority_access_development.py",
    "run_indoor_spatial_information_access_development.py",
    "run_indoor_spatial_context_transfer.py",
])
def test_other_runners_reuse_repository_state_with_their_own_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str,
) -> None:
    import autorole.utils.provenance as provenance

    source = Path(__file__).resolve().parents[1] / "scripts/data" / script
    spec = importlib.util.spec_from_file_location(f"cleanup_{source.stem}", source)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    calls = []

    def shared(root):
        calls.append(root)
        return "head", "?? preserved-human-work\n"

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(provenance, "repository_state", shared)
    assert runner._repository_state() == ("head", "?? preserved-human-work\n")
    assert calls == [tmp_path]
    if script == "run_uk_air_london_pm25_event_value.py":
        assert runner._exclusive_json is write_exclusive_json


@pytest.mark.parametrize("script,module,load,run,compute_module", [
    ("uk_air_london_pm25_event_value", "uk_air_london_pm25_event_value_experiment",
     "load_event_value_config", "run_event_value_experiment", None),
    ("uk_air_london_pm25_context_transfer", "uk_air_london_pm25_context_experiment",
     "load_context_transfer_config", "run_context_transfer_experiment", None),
    ("indoor_spatial_active_role_development", "indoor_spatial_patterns_active_role_development",
     "load_active_role_config", "run_active_role_development_matrix", None),
    ("indoor_spatial_patterns_development", "indoor_spatial_patterns_matrix_config",
     "load_development_matrix_config", "run_development_matrix", "indoor_spatial_patterns_development"),
    ("indoor_spatial_priority_access_development", "indoor_spatial_patterns_priority_access_development",
     "load_priority_access_config", "run_priority_access_development_matrix", None),
    ("indoor_spatial_information_access_development", "indoor_spatial_patterns_information_access_development",
     "load_information_access_config", "run_information_access_development", None),
    ("indoor_spatial_context_transfer", "indoor_spatial_patterns_context_transfer_experiment",
     "load_context_transfer_config", "run_context_transfer_experiment", None),
])
def test_other_shared_helpers_reach_actual_compute_boundary_without_running_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    script: str, module: str, load: str, run: str, compute_module: str | None,
) -> None:
    source = Path(__file__).resolve().parents[1] / "scripts/data" / f"run_{script}.py"
    spec = importlib.util.spec_from_file_location(f"cleanup_preflight_{script}", source)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    implementation = importlib.import_module(f"autorole.data.{module}")
    compute = importlib.import_module(f"autorole.data.{compute_module}") if compute_module else implementation
    config_path = tmp_path / "config.yaml"
    config_path.write_text("synthetic fixture\n", encoding="utf-8")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "_repository_state", lambda: ("head", ""))
    monkeypatch.setattr(implementation, "DEFAULT_CONFIG", config_path)
    monkeypatch.setattr(implementation, load, lambda _: {"output_json": "outputs/never-created.json"})
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    checked = []

    def ignored(command, **kwargs):
        checked.append(command)
        return SimpleNamespace(returncode=0)

    class ComputeBoundaryReached(Exception):
        pass

    def forbidden(**kwargs):
        raise ComputeBoundaryReached

    monkeypatch.setattr(runner.subprocess, "run", ignored)
    monkeypatch.setattr(compute, run, forbidden)
    with pytest.raises(ComputeBoundaryReached):
        runner.main(["--actual", "--config", str(config_path)])
    assert checked == [["git", "check-ignore", "-q", str(tmp_path / "outputs/never-created.json")]]
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("suffix", ["opportunity", "native_recovery", "causal_acquisition"])
def test_remaining_epa_runners_delegate_shared_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str,
) -> None:
    source = Path(__file__).resolve().parents[1] / "scripts/data" / f"run_epa_aqs_pm25_{suffix}.py"
    spec = importlib.util.spec_from_file_location(f"cleanup_remaining_{suffix}", source)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner._exclusive_json is write_exclusive_json
    seen = []
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "repository_state", lambda root: (seen.append(root) or ("head", "?? dirty\n")))
    assert runner._repository_state() == ("head", "?? dirty\n")
    assert seen == [tmp_path]
