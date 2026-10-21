from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
from pathlib import Path
import os
import stat
import subprocess
import sys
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


@pytest.mark.parametrize("case", ["match", "modified", "outside", "git_failure"])
def test_committed_bytes_preserves_launch_identity(tmp_path: Path, monkeypatch, case: str) -> None:
    import autorole.utils.provenance as provenance

    root = tmp_path / "repo"
    root.mkdir()
    path = root / "config.yaml" if case != "outside" else tmp_path / "foreign.yaml"
    path.write_bytes(b"working bytes")
    calls = []

    def check_output(command, *, cwd):
        calls.append((command, cwd))
        if case == "git_failure":
            raise subprocess.CalledProcessError(128, command)
        return b"different bytes" if case == "modified" else b"working bytes"

    monkeypatch.setattr(provenance.subprocess, "check_output", check_output)
    if case == "outside":
        with pytest.raises(ValueError):
            provenance.committed_bytes(path, root, "retained-launch-head")
        assert calls == []
    else:
        if case == "modified":
            with pytest.raises(RuntimeError, match="config.yaml differs from the launch commit"):
                provenance.committed_bytes(path, root, "retained-launch-head")
        elif case == "git_failure":
            with pytest.raises(subprocess.CalledProcessError):
                provenance.committed_bytes(path, root, "retained-launch-head")
        else:
            assert provenance.committed_bytes(path, root, "retained-launch-head") == b"working bytes"
        assert calls == [(["git", "show", "retained-launch-head:config.yaml"], root)]
    assert path.read_bytes() == b"working bytes"


@pytest.mark.parametrize("stem", [
    "robust_raw_pooling", "calibrated_late_fusion", "paid_router_confirmation",
    "task_fusion", "expert_correctness",
])
def test_fogstar_committed_bytes_delegates_current_launch_state(stem: str, tmp_path: Path) -> None:
    from autorole.utils.provenance import committed_bytes

    path = Path(__file__).resolve().parents[1] / f"scripts/data/run_fogstar_{stem}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "autorole.utils.provenance"
        and any(alias.name == "committed_bytes" and alias.asname == "_committed_bytes_from"
                for alias in node.names)
        for node in tree.body
    )
    wrapper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "_committed_bytes")
    captured = []
    namespace = {"Path": Path, "_committed_bytes_from": lambda *args: captured.append(args) or b"fixture",
                 "ROOT": tmp_path, "LAUNCH_STATE": ("initial-head", ())}
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), str(path), "exec"), namespace)
    namespace["ROOT"] = tmp_path / "updated-root"
    namespace["LAUNCH_STATE"] = ("updated-head", ())
    candidate = tmp_path / "input.yaml"
    assert namespace["_committed_bytes"](candidate) == b"fixture"
    assert captured == [(candidate, namespace["ROOT"], "updated-head")]
    assert callable(committed_bytes)


@pytest.mark.parametrize('case', ['ignored', 'outside', 'existing', 'broken_symlink', 'live_symlink', 'unignored', 'git_failure'])
def test_safe_ignored_output_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    import autorole.utils.provenance as provenance
    root = tmp_path / 'repo'; output = root / 'outputs'; output.mkdir(parents=True)
    path = output / 'result.json'
    if case == 'outside': path = root / 'outside.json'
    if case == 'existing': path.write_text('unchanged')
    if case == 'broken_symlink': path.symlink_to(root / 'missing')
    if case == 'live_symlink':
        target = root / 'target'; target.write_text('unchanged'); path.symlink_to(target)
    calls = []
    def run(args, *, cwd, check):
        calls.append((args, cwd, check))
        if case == 'git_failure': raise OSError('git failed')
        return SimpleNamespace(returncode=1 if case == 'unignored' else 0)
    monkeypatch.setattr(provenance.subprocess, 'run', run)
    if case == 'ignored':
        assert provenance.safe_ignored_output(path, output, root) == path.resolve(strict=False)
        assert not path.exists()
    elif case == 'git_failure':
        with pytest.raises(OSError, match='git failed'): provenance.safe_ignored_output(path, output, root)
    else:
        with pytest.raises(FileExistsError, match='unsafe, tracked, or existing output'):
            provenance.safe_ignored_output(path, output, root)
    assert calls == [(['git', 'check-ignore', '-q', str(path)], root, False)]
    if case == 'existing': assert path.read_text() == 'unchanged'
    if case == 'live_symlink': assert target.read_text() == 'unchanged' and path.is_symlink()
    if case == 'broken_symlink': assert path.is_symlink() and not (root / 'missing').exists()


def test_safe_ignored_output_runner_delegates_current_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance
    path = Path(__file__).resolve().parents[1] / 'scripts/data/run_beijing_pm25_loss_sensitivity.py'
    saved_path = list(sys.path)
    envkeys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    saved_env = {k: os.environ.get(k) for k in envkeys}
    try:
        spec = importlib.util.spec_from_file_location('safe_output_runner_test', path)
        assert spec is not None and spec.loader is not None
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    finally:
        sys.path[:] = saved_path
        for key, value in saved_env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
    captured = []
    monkeypatch.setattr(provenance, 'safe_ignored_output', lambda *args: captured.append(args) or tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path / 'new-root')
    monkeypatch.setattr(runner, 'OUTPUT_ROOT', tmp_path / 'new-output')
    candidate = tmp_path / 'value'
    assert runner._safe_output(candidate) == tmp_path
    assert captured == [(candidate, runner.OUTPUT_ROOT, runner.ROOT)]


def test_safe_ignored_output_respects_real_git_tracking_without_creating_output(tmp_path: Path) -> None:
    from autorole.utils.provenance import safe_ignored_output

    repository = tmp_path / "repository"
    subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
    (repository / ".gitignore").write_text("outputs/\n", encoding="utf-8")
    output = repository / "outputs"
    candidate = output / "result.json"
    assert safe_ignored_output(candidate, output, repository) == candidate
    assert not output.exists()
    output.mkdir()
    tracked = output / "tracked.json"
    tracked.write_text("protected", encoding="utf-8")
    subprocess.run(["git", "add", "--force", "outputs/tracked.json"], cwd=repository, check=True)
    tracked.unlink()  # Still tracked in the index despite having an ignored parent.
    with pytest.raises(FileExistsError, match="unsafe, tracked, or existing output"):
        safe_ignored_output(tracked, output, repository)
    assert not tracked.exists() and not candidate.exists()


@pytest.mark.parametrize("script", [
    "run_battledim_continuous_false_alarm_root_cause.py",
    "run_battledim_multimodal_data_sufficiency.py",
    "run_battledim_persistent_selector_detector_matrix.py",
    "run_battledim_reporter_dropout_opportunity.py",
    "run_battledim_online_calibration.py",
    "run_battledim_robust_quantile.py",
])
def test_strict_json_runner_delegation(script: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    parser = getattr(provenance, "strict_json_object", None)
    assert callable(parser)
    path = Path(__file__).resolve().parents[1] / "scripts/data" / script
    monkeypatch.syspath_prepend(str(path.parents[2] / "src"))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, os.environ.get(name, "1"))
    spec = importlib.util.spec_from_file_location("strict_json_runner", path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner._strict_json is parser


@pytest.mark.parametrize("raw,expected,error", [
    (b'{"nested":{"values":[1,null,true]}}', {"nested": {"values": [1, None, True]}}, None),
    ('{"word":"é"}'.encode("utf-16"), {"word": "é"}, None),
    (b'\xef\xbb\xbf{}', {}, None),
    (b'{"x":1,"x":2}', None, "duplicate JSON key in fixture: x"),
    (b'{"nested":{"x":1,"x":2}}', None, "duplicate JSON key in fixture: x"),
    (b'{"x":NaN}', None, "NaN"),
    (b'{"x":Infinity}', None, "Infinity"),
    (b'{"x":-Infinity}', None, "-Infinity"),
    (b'[]', None, "fixture is not a JSON object"),
    (b'null', None, "fixture is not a JSON object"),
    (b'{"x":', None, "Expecting value"),
])
def test_strict_json_object_preserves_legacy_validation(raw, expected, error) -> None:
    import autorole.utils.provenance as provenance

    if error is None:
        assert provenance.strict_json_object(raw, "fixture") == expected
    else:
        with pytest.raises(ValueError, match=error):
            provenance.strict_json_object(raw, "fixture")


@pytest.mark.parametrize("script", [
    "run_battledim_common_mode_fault.py",
    "run_battledim_continuous_false_alarm_root_cause.py",
    "run_battledim_continuous_mechanism_matrix.py",
    "run_battledim_joint_fault_signal.py",
    "run_battledim_multimodal_data_sufficiency.py",
    "run_battledim_online_calibration.py",
    "run_battledim_persistent_selector_detector_matrix.py",
    "run_battledim_reporter_dropout_opportunity.py",
    "run_battledim_robust_quantile.py",
    "run_battledim_task_semantics_audit.py",
    "run_beijing_pm25_active_access_factorial.py",
    "run_beijing_pm25_consumed_opportunity_audit.py",
    "run_beijing_pm25_context_feature_attribution.py",
    "run_beijing_pm25_context_fresh_confirmation.py",
    "run_beijing_pm25_continuous_event_frontier.py",
    "run_beijing_pm25_hybrid_attribution.py",
    "run_beijing_pm25_hybrid_sampling.py",
    "run_beijing_pm25_loss_fresh.py",
    "run_beijing_pm25_loss_replication.py",
    "run_beijing_pm25_loss_sensitivity.py",
    "run_beijing_pm25_persistence_hazard.py",
    "run_beijing_pm25_priced_access_frontier.py",
    "run_beijing_pm25_task_value_replication.py",
    "run_beijing_pm25_task_value_trigger.py",
    "run_chirpbox_active_monitoring.py",
    "run_daphnet_causal_controller.py",
    "run_daphnet_patient_calibrated_selective_adapter.py",
    "run_daphnet_patient_local_residual_risk.py",
    "run_daphnet_patient_calibrated_opportunity.py",
    "run_daphnet_patient_calibration_transfer_diagnostic.py",
    "run_daphnet_responsibility_persistence.py",
    "run_daphnet_prefix_conditioned_teacher.py",
    "run_daphnet_active_probe.py",
    "run_daphnet_selective_prefix_ensemble.py",
    "run_daphnet_within_block_prefix.py",
    "run_daphnet_patient_calibrated_reference_audit.py",
    "run_daphnet_temporal_allocation.py",
    "run_daphnet_action_family_ceiling.py",
    "run_exathlon_cpu_contention_matrix.py",
    "run_exathlon_held_calibration.py",
    "run_exathlon_robust_quantile.py",
    "run_exathlon_sequential_root_cause.py",
    "run_exathlon_system_calibration.py",
    "run_fogstar_calibrated_late_fusion.py",
    "run_fogstar_event_opportunity.py",
    "run_fogstar_event_triggered_router.py",
    "run_fogstar_expert_correctness.py",
    "run_fogstar_paid_router.py",
    "run_fogstar_paid_router_confirmation.py",
    "run_fogstar_persistent_router.py",
    "run_fogstar_robust_raw_pooling.py",
    "run_fogstar_task_fusion.py",
    "run_intel_dynamic_receiver_delay.py",
    "run_intel_dynamic_receiver_teacher.py",
    "run_intel_event_aggregate_link_frontier.py",
    "run_intel_event_expected_value_frontier.py",
    "run_intel_event_load_feedback_frontier.py",
    "run_intel_event_selector_decoder_attribution.py",
    "run_intel_freshness_health_factorial.py",
    "run_intel_material_error_age_diagnostic.py",
    "run_intel_material_risk_safety_factorial.py",
    "run_intel_paid_delivery_receipt.py",
    "run_intel_receiver_belief_feedback_factorial.py",
    "run_intel_receiver_polling.py",
    "run_intel_selector_decoder_attribution_v2.py",
    "run_intel_structured_receiver_posterior.py",
    "run_intel_wall_clock_event_frontier.py",
    "run_orebro_native_event_feature_pilot.py",
    "run_orebro_release_contention_completion.py",
    "run_orebro_release_contention_diagnostic.py",
    "run_orebro_release_detection_root_cause.py",
    "run_orebro_release_duplicate_suppression.py",
    "run_orebro_release_semantics_audit.py",
    "run_orebro_release_spatial_contention.py",
    "run_orebro_release_spatial_contention_confirmation.py",
    "run_orebro_spatial_likelihood_root_cause.py",
    "run_room_climate_causal_decoder.py",
    "run_room_climate_delta_frontier_audit.py",
    "run_room_climate_event_code_selector.py",
    "run_room_climate_matched_logit_selector.py",
    "run_room_climate_readiness.py",
    "run_room_climate_reporting_matrix.py",
    "run_room_climate_residual_burst.py",
    "run_room_climate_task_domain_audit.py",
    "run_room_climate_timing_content_factorial.py",
    "run_spatial_event_censored_belief_fit.py",
    "run_spatial_event_finite_hop.py",
    "run_spatial_event_opportunity.py",
    "run_spatial_event_predictive_belief_train.py",
    "run_spatial_event_reporter_lease.py",
    "run_spatial_event_reporter_lease_phase.py",
    "run_spatial_event_spatial_likelihood_train.py",
    "run_spatial_event_temporal_evidence_fit.py",
    "run_spatial_event_temporal_root_cause_train.py",
    "run_spatial_event_temporal_summary_fit.py",
    "run_spatial_event_temporal_summary_validation.py",
    "run_spatial_event_triggered_renewal.py",
])
def test_preserialized_writer_consumers_delegate(script: str) -> None:
    import autorole.utils.provenance as provenance

    assert callable(provenance.write_exclusive_json_preserialized)
    path = Path(__file__).resolve().parents[1] / "scripts/data" / script
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert any(isinstance(node, ast.ImportFrom) and node.module == "autorole.utils.provenance"
               and any(alias.name == "write_exclusive_json_preserialized" and alias.asname == "_exclusive_json"
                       for alias in node.names) for node in ast.walk(tree))
    assert not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_exclusive_json"
                   for node in tree.body)


@pytest.mark.parametrize("script", [
    "run_mhealth_paid_tiny_union_aco.py",
    "run_opportunity_sequential_anchor_acquisition.py",
    "run_opportunity_dynamic_anchor.py",
    "run_opportunity_recurrent_acquisition.py",
])
def test_plain_preserialized_writer_delegation(script: str) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/data" / script
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wrapper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_exclusive_json")
    assert any(isinstance(node, ast.ImportFrom) and node.module == "autorole.utils.provenance"
               and any(alias.name == "write_exclusive_json_preserialized" for alias in node.names)
               for node in ast.walk(wrapper))
    calls = [node for node in ast.walk(wrapper) if isinstance(node, ast.Call)]
    assert any(isinstance(node.func, ast.Name) and node.func.id == "write_exclusive_json_preserialized"
               and len(node.args) == 2 and isinstance(node.args[1], ast.Call)
               and isinstance(node.args[1].func, ast.Name) and node.args[1].func.id == "_plain"
               for node in calls)


def test_plain_preserialized_writer_passes_converted_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    path = Path(__file__).resolve().parents[1] / "scripts/data/run_opportunity_sequential_anchor_acquisition.py"
    spec = importlib.util.spec_from_file_location("plain_writer_runner", path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    seen = []
    monkeypatch.setattr(provenance, "write_exclusive_json_preserialized", lambda *args: seen.append(args))
    class Scalar:
        def item(self):
            return 7
    output = tmp_path / "result.json"
    runner._exclusive_json(output, {1: (Scalar(),)})
    assert seen == [(output, {"1": [7]})]
    assert not output.exists()


def test_preserialized_writer_bytes_private_umask_and_no_fsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    monkeypatch.setattr(os, "fsync", lambda _: pytest.fail("unexpected fsync"))
    path = tmp_path / "nested" / "result.json"
    previous = os.umask(0)
    try:
        provenance.write_exclusive_json_preserialized(path, {"z": 1, "a": "é"})
    finally:
        os.umask(previous)
    assert path.read_bytes() == b'{\n  "a": "\\u00e9",\n  "z": 1\n}\n'
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_preserialized_writer_cloexec_matches_legacy_python_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    original = os.open
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    legacy = original(tmp_path / "legacy.json", flags, 0o600)
    try:
        legacy_inheritable = os.get_inheritable(legacy)
    finally:
        os.close(legacy)
    observed = []
    def open_and_check(*args, **kwargs):
        descriptor = original(*args, **kwargs)
        observed.append(os.get_inheritable(descriptor))
        return descriptor
    monkeypatch.setattr(os, "open", open_and_check)
    provenance.write_exclusive_json_preserialized(tmp_path / "shared.json", {})
    assert observed == [legacy_inheritable] == [False]


def test_preserialized_writer_without_optional_cloexec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    monkeypatch.delattr(os, "O_CLOEXEC", raising=False)
    output = tmp_path / "result.json"
    provenance.write_exclusive_json_preserialized(output, {"x": 1})
    assert output.read_bytes() == b'{\n  "x": 1\n}\n'
    assert stat.S_IMODE(output.stat().st_mode) == 0o600


@pytest.mark.parametrize("payload,error", [({"x": float("nan")}, ValueError), ({"x": object()}, TypeError)])
def test_preserialized_writer_rejects_before_parent_creation(tmp_path: Path, payload, error) -> None:
    import autorole.utils.provenance as provenance

    path = tmp_path / "absent" / "result.json"
    with pytest.raises(error):
        provenance.write_exclusive_json_preserialized(path, payload)
    assert not path.parent.exists()


def test_preserialized_writer_preserves_existing_and_dangling_symlink(tmp_path: Path) -> None:
    import autorole.utils.provenance as provenance

    existing = tmp_path / "existing.json"
    existing.write_bytes(b"original")
    link = tmp_path / "dangling.json"
    link.symlink_to(tmp_path / "missing")
    for path in (existing, link):
        with pytest.raises(FileExistsError):
            provenance.write_exclusive_json_preserialized(path, {"new": True})
    assert existing.read_bytes() == b"original" and link.is_symlink()
    assert not (tmp_path / "missing").exists()


def test_preserialized_writer_failed_write_removes_partial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.utils.provenance as provenance

    original = os.fdopen
    class BrokenStream:
        def __init__(self, descriptor, mode):
            self.stream = original(descriptor, mode)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def write(self, raw):
            self.stream.write(raw[:1])
            raise OSError("write failed")
    monkeypatch.setattr(os, "fdopen", BrokenStream)
    path = tmp_path / "result.json"
    with pytest.raises(OSError, match="write failed"):
        provenance.write_exclusive_json_preserialized(path, {"x": 1})
    assert not path.exists()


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


@pytest.mark.parametrize("script", ["run_battledim_ordered_graph.py", "run_battledim_reporting_opportunity.py"])
def test_lazy_file_hash_consumers_delegate_without_opening_files(script, tmp_path, monkeypatch) -> None:
    import autorole.utils.provenance as provenance

    path = Path(__file__).resolve().parents[1] / "scripts/data" / script
    spec = importlib.util.spec_from_file_location(f"cleanup_hash_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    monkeypatch.setattr(provenance, "sha256_path", lambda path: calls.append(path) or "shared digest")
    source = tmp_path / "not-created.bin"
    assert module._sha256(source) == "shared digest"
    assert calls == [source]
    assert not source.exists()


@pytest.mark.parametrize("payload", [b"", b"source bytes\x00\xff", b"x" * (2 * 1024 * 1024 + 7)],
                         ids=["empty", "binary", "two-stream-chunks-plus-seven"])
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


@pytest.mark.parametrize("status", [
    "",
    " M tracked\n?? z-last\n?? a first\nR  old -> new\n",
    '?? "quoted path"\n M leading\n\n?? duplicate\n?? duplicate\n',
])
def test_repository_state_paths_preserves_partition_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    import autorole.utils.provenance as provenance

    calls = []
    monkeypatch.setattr(provenance, "repository_state", lambda root: (calls.append(root) or ("head", status)))
    helper = getattr(provenance, "repository_state_paths", None)
    assert callable(helper)
    lines = status.splitlines()
    assert helper(tmp_path) == (
        "head",
        tuple(line for line in lines if not line.startswith("?? ")),
        tuple(sorted(line[3:] for line in lines if line.startswith("?? "))),
    )
    assert calls == [tmp_path]


@pytest.mark.parametrize("script", [
    "run_batadal_all_scada_modality_capacity_rootcause.py",
    "run_batadal_tail_calibrated_fusion_rootcause.py",
    "run_batadal_pressure_suitability.py",
    "run_epa_aqs_pm25_exact_conflict_slots.py",
    "run_epa_aqs_pm25_task_conflict_slots.py",
])
def test_partitioned_state_runners_reuse_helper_with_current_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str,
) -> None:
    import autorole.utils.provenance as provenance

    source = Path(__file__).resolve().parents[1] / "scripts/data" / script
    spec = importlib.util.spec_from_file_location("partitioned_state_runner", source)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    calls = []
    expected = ("head", (" M Makefile",), ("weekly repair.py",))
    helper = getattr(provenance, "repository_state_paths", None)
    assert callable(helper)
    monkeypatch.setattr(provenance, "repository_state_paths", lambda root: (calls.append(root) or expected))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert runner._repository_state() == expected
    assert calls == [tmp_path]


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


@pytest.mark.parametrize("status", ["", " M tracked\n?? untracked\n", "R  old -> new\r\n", "?? 数据\n"])
def test_repository_state_lines_preserves_historical_calls_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    from autorole.utils.provenance import repository_state_lines

    calls = []

    def check_output(command, **kwargs):
        calls.append((command, kwargs))
        return " abc123\n" if command[1] == "rev-parse" else status

    monkeypatch.setattr(subprocess, "check_output", check_output)
    assert repository_state_lines(tmp_path) == ("abc123", tuple(status.splitlines()))
    assert calls == [
        (["git", "rev-parse", "HEAD"], {"cwd": tmp_path, "text": True}),
        (["git", "status", "--porcelain=v1", "--untracked-files=all"], {"cwd": tmp_path, "text": True}),
    ]


@pytest.mark.parametrize("failed_call", [1, 2])
def test_repository_state_lines_preserves_git_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_call: int,
) -> None:
    from autorole.utils.provenance import repository_state_lines

    calls = []
    error = subprocess.CalledProcessError(128, ["git"], output="failure")

    def check_output(command, **kwargs):
        calls.append(command)
        if len(calls) == failed_call:
            raise error
        return "head\n"

    monkeypatch.setattr(subprocess, "check_output", check_output)
    with pytest.raises(subprocess.CalledProcessError) as captured:
        repository_state_lines(tmp_path)
    assert captured.value is error
    assert len(calls) == failed_call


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
