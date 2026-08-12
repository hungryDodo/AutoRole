"""RED/GREEN tests for the train/validation-only N0 UCI proxy screen."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import inspect

import numpy as np
import pytest
import torch

from autorole.train.n0_uci_proxy_contract import (
    CONFIG_PATH,
    EXPECTED_RESOURCE_FILE_SHA256,
    EXPECTED_RESOURCE_PROJECTION_SHA256,
    build_dry_plan,
    load_config,
    load_resource_rows,
    validate_config,
)
from autorole.train.n0_uci_proxy_data import load_uci_proxy_cycles
from autorole.train.n0_uci_proxy_model import (
    N0UciProxyModel,
    deterministic_reconstruction_mask,
    proxy_cycle_metrics,
    proxy_losses,
)
from autorole.train.n0_uci_proxy_runner import (
    _context,
    _schedule,
    _train_candidate,
    select_family_shortlist,
    source_manifest,
)
from autorole.train.n0_uci_proxy_validation import _training_loss_float32, validate_result


ROOT = Path(__file__).resolve().parents[1]


def test_dry_plan_exists_before_any_training() -> None:
    plan = build_dry_plan()
    assert plan["dry_run"] is True
    assert plan["candidate_count"] == 12
    assert plan["test_access"] is False
    assert plan["seeds"] == [31, 47]
    assert plan["updates_per_run"] == 128


def test_dry_plan_is_data_and_resource_free(monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.train.n0_uci_proxy_data as data_module
    import autorole.train.n0_uci_proxy_contract as contract_module

    monkeypatch.setattr(data_module, "load_uci_proxy_cycles", lambda *_: (_ for _ in ()).throw(AssertionError("data opened")))
    monkeypatch.setattr(contract_module, "load_resource_rows", lambda *_: (_ for _ in ()).throw(AssertionError("resource opened")))
    assert build_dry_plan()["data_access"] is False


def test_config_is_strict_and_semantically_frozen(tmp_path: Path) -> None:
    config = load_config()
    validate_config(config)
    changed = copy.deepcopy(config)
    changed["training"]["updates"] = 129
    with pytest.raises(ValueError):
        validate_config(changed)
    changed = copy.deepcopy(config)
    changed["evaluation"]["relative_tolerance"] = 0.03
    with pytest.raises(ValueError):
        validate_config(changed)
    changed = copy.deepcopy(config)
    changed["data"]["forbidden_namespaces"] = []
    with pytest.raises(ValueError):
        validate_config(changed)
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(raw.replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,'), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(duplicate, require_canonical=False)


def test_resource_join_requires_exact_ignored_screen() -> None:
    resource_sha, projection_sha, rows = load_resource_rows(load_config())
    assert len(resource_sha) == 64
    assert resource_sha == EXPECTED_RESOURCE_FILE_SHA256
    assert projection_sha == EXPECTED_RESOURCE_PROJECTION_SHA256
    assert len(rows) == 12
    assert rows["gru_mlp_micro"] == {
        "exact_shared_parameter_count": 8019,
        "projected_int8_weight_bytes": 8019,
        "full_mailbox_affine_macs_per_node_step": 7776,
    }


def test_resource_join_rejects_re_signed_invalid_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autorole.train.n0_uci_proxy_contract as contract

    report = json.loads(contract.RESOURCE_PATH.read_text(encoding="utf-8"))
    report["source_closure"][0]["sha256"] = "0" * 64
    report["source_closure_sha256"] = "1" * 64
    report["rows"][0]["inference"]["median_sequence_us"] = float("nan")
    root = tmp_path / "project"
    target = root / "runs" / "n0" / "_exploratory" / contract.RESOURCE_PATH.name
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(report, allow_nan=True), encoding="utf-8")
    monkeypatch.setattr(contract, "PROJECT_ROOT", root)
    monkeypatch.setattr(contract, "RESOURCE_PATH", target)
    with pytest.raises(ValueError, match="artifact bytes changed"):
        contract.load_resource_rows(load_config())


def test_real_loader_exposes_only_train_and_validation_cycles() -> None:
    data = load_uci_proxy_cycles(load_config())
    assert data.train_values.shape == (1705, 60, 6, 1)
    assert data.validation_values.shape == (236, 60, 6, 1)
    assert data.train_values.dtype == np.float32
    assert data.train_mask.dtype == np.bool_
    assert data.train_values.flags.writeable is False
    assert data.validation_values.flags.writeable is False
    assert not set(data.train_cycle_ids).intersection(data.validation_cycle_ids)
    assert all("cycle_" in item and ":profile_" in item for item in data.train_cycle_ids)


def test_real_loader_never_decodes_test_or_opens_label_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autorole.train.n0_uci_proxy_data as data_module

    decoded: list[str] = []
    opened: list[str] = []
    original_decode = data_module._decode_observable_cycle
    original_open = data_module.ZipFile.open

    def guarded_decode(value_raw: bytes, mask_raw: bytes, *, split: str):
        if split == "test":
            raise AssertionError("test values must never reach the array decoder")
        decoded.append(split)
        return original_decode(value_raw, mask_raw, split=split)

    def tracked_open(self, name, *args, **kwargs):
        opened.append(name.filename if hasattr(name, "filename") else str(name))
        return original_open(self, name, *args, **kwargs)

    monkeypatch.setattr(data_module, "_decode_observable_cycle", guarded_decode)
    monkeypatch.setattr(data_module.ZipFile, "open", tracked_open)
    data = load_uci_proxy_cycles(load_config())
    assert decoded.count("train") == len(data.train_cycle_ids) == 1705
    assert decoded.count("val") == len(data.validation_cycle_ids) == 236
    assert set(decoded) == {"train", "val"}
    assert opened == ["x.npy", "mask.npy"]


def test_test_cycle_decoder_is_fail_closed() -> None:
    import autorole.train.n0_uci_proxy_data as data_module

    raw = bytes(60 * 6 * 4)
    with pytest.raises(ValueError, match="cannot be decoded"):
        data_module._decode_observable_cycle(raw, raw, split="test")


def test_mask_is_deterministic_and_exact_ratio() -> None:
    ids = ("cycle_a", "cycle_b")
    left = deterministic_reconstruction_mask(ids, steps=60, nodes=6, ratio=0.25, seed=11)
    right = deterministic_reconstruction_mask(ids, steps=60, nodes=6, ratio=0.25, seed=11)
    other = deterministic_reconstruction_mask(ids, steps=60, nodes=6, ratio=0.25, seed=12)
    assert torch.equal(left, right)
    assert not torch.equal(left, other)
    assert left.flatten(1).sum(dim=1).tolist() == [90, 90]


def test_fixed_path_mailbox_has_no_step_zero_or_dynamic_neighbors() -> None:
    messages = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
    empty, empty_mask, empty_ids = N0UciProxyModel._prior_mailbox(messages, False)
    assert not empty_mask.any()
    assert torch.count_nonzero(empty) == 0
    assert torch.all(empty_ids == -1)
    mailbox, mask, sender_ids = N0UciProxyModel._prior_mailbox(messages, True)
    assert mask[0].sum(dim=1).tolist() == [1, 2, 2, 2, 2, 1]
    assert sender_ids[0, 0].tolist() == [-1, 1, -1, -1, -1, -1]
    assert sender_ids[0, 3].tolist() == [-1, -1, 2, -1, 4, -1]
    assert torch.equal(mailbox[:, 3, 2], messages[:, 2])
    assert torch.equal(mailbox[:, 3, 4], messages[:, 4])


@pytest.mark.parametrize("candidate", ["gru_mlp_micro", "tcn_gru_micro", "set_message_gru_micro"])
def test_proxy_model_runs_causal_full_and_zero_mailbox(candidate: str) -> None:
    torch.manual_seed(3)
    model = N0UciProxyModel(candidate)
    values = torch.randn(2, 6, 6, 1)
    observed = torch.ones_like(values, dtype=torch.bool)
    hidden = deterministic_reconstruction_mask(("a", "b"), steps=6, nodes=6, ratio=0.25, seed=4)
    visible = observed & ~hidden
    full = model.rollout(values, observed, visible)
    zero = model.rollout(values, observed, visible, zero_mailbox=True)
    assert full.reconstruction.shape == values.shape
    assert full.forecast.shape == values.shape
    reconstruction, forecast = proxy_losses(full, values, hidden)
    cycle_reconstruction, cycle_forecast = proxy_cycle_metrics(full, values, hidden)
    assert reconstruction > 0 and forecast > 0
    assert cycle_reconstruction.shape == (2,)
    assert cycle_forecast.shape == (2,)
    assert not torch.equal(full.reconstruction[:, 1:], zero.reconstruction[:, 1:])


def test_schedule_is_deterministic_balanced_and_in_range() -> None:
    left = _schedule(17, 5, 8, 31)
    right = _schedule(17, 5, 8, 31)
    assert torch.equal(left, right)
    assert left.shape == (5, 8)
    assert int(left.min()) >= 0 and int(left.max()) < 17
    assert len(set(left.flatten()[:17].tolist())) == 17


def test_tiny_real_training_is_reproducible_and_freezes_role_action_heads() -> None:
    config = load_config()
    tiny = copy.deepcopy(config)
    tiny["training"]["updates"] = 2
    tiny["training"]["batch_cycles"] = 2
    data = load_uci_proxy_cycles(config)
    context = _context(data, tiny, 31)
    resource = load_resource_rows(config)[2]["gru_mlp_micro"]
    first = _train_candidate("gru_mlp_micro", 31, context, tiny, resource)
    second = _train_candidate("gru_mlp_micro", 31, context, tiny, resource)
    assert first == second
    assert len(first["training_history"]) == 2
    assert len(first["validation_cycles"]) == 236
    assert first["role_action_parameter_count_frozen"] == 363
    assert first["role_action_initial_sha256"] == first["role_action_final_sha256"]
    assert first["initial_state_sha256"] != first["final_state_sha256"]
    assert first["validation"]["primary"] > 0


def test_training_loss_validation_replays_torch_float32_not_python_float64() -> None:
    expected = float(
        (torch.tensor(0.1, dtype=torch.float32) + torch.tensor(0.2, dtype=torch.float32)) / 2.0
    )
    assert _training_loss_float32(0.1, 0.2) == expected
    assert _training_loss_float32(0.1, 0.2) != (0.1 + 0.2) / 2.0


def test_family_shortlist_is_smallest_candidate_within_tolerance() -> None:
    rows = []
    values = {
        "gru_mlp": [1.01, 1.0, 0.99, 0.98],
        "tcn_gru": [1.4, 1.0, 0.99, 0.98],
        "set_message_gru": [0.8, 0.79, 0.78, 0.77],
    }
    for family, scores in values.items():
        for tier, score in zip(("micro", "small", "base", "large"), scores, strict=True):
            for seed in (31, 47):
                rows.append({
                    "candidate_id": f"{family}_{tier}",
                    "seed": seed,
                    "validation": {"primary": float(score)},
                })
    selected = select_family_shortlist(rows, 0.02)
    assert [row["candidate_id"] for row in selected] == [
        "gru_mlp_base", "tcn_gru_base", "set_message_gru_base",
    ]
    with pytest.raises(ValueError):
        select_family_shortlist(rows, 0.03)


def test_result_validator_recomputes_metrics_shortlist_and_result_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autorole.train.n0_uci_proxy_validation as validation

    config = load_config()
    data = load_uci_proxy_cycles(config)
    contexts = {seed: _context(data, config, seed) for seed in (31, 47)}
    resource_sha, resource_projection_sha, resources = load_resource_rows(config)
    run_rows = []
    for candidate, spec in __import__(
        "autorole.models.n0_candidates", fromlist=["n0_candidate_specs"]
        ).n0_candidate_specs().items():
        for seed in (31, 47):
            context = contexts[seed]
            cycles = [
                {
                    "cycle_id": cycle_id,
                    "reconstruction_rmse": 1.0,
                    "forecast_rmse": 1.0,
                    "primary": 1.0,
                    "zero_mailbox_reconstruction_rmse": 1.1,
                    "zero_mailbox_forecast_rmse": 1.1,
                    "zero_mailbox_primary": 1.1,
                }
                for cycle_id in context.validation_cycle_ids
            ]
            validation_aggregate = {
                "reconstruction_rmse": 1.0,
                "forecast_rmse": 1.0,
                "primary": 1.0,
                "zero_mailbox_reconstruction_rmse": 1.1,
                "zero_mailbox_forecast_rmse": 1.1,
                "zero_mailbox_primary": 1.1,
                "message_relative_gain": (1.1 - 1.0) / 1.1,
            }
            run_rows.append({
                "candidate_id": candidate,
                "family": spec.family,
                "tier": spec.tier,
                "seed": seed,
                "exact_shared_parameter_count": resources[candidate]["exact_shared_parameter_count"],
                "dataset_specific_parameter_count": 4 * spec.hidden_dim + 2,
                "role_action_parameter_count_frozen": 11 * spec.hidden_dim + 11,
                "role_action_initial_sha256": "2" * 64,
                "role_action_final_sha256": "2" * 64,
                "optimized_parameter_count": spec.exact_shared_parameter_count
                + 4 * spec.hidden_dim + 2 - (11 * spec.hidden_dim + 11),
                "projected_int8_weight_bytes": resources[candidate]["projected_int8_weight_bytes"],
                "full_mailbox_affine_macs_per_node_step": resources[candidate]["full_mailbox_affine_macs_per_node_step"],
                "initial_state_sha256": "0" * 64,
                "final_state_sha256": "1" * 64,
                "training_schedule_sha256": context.schedule_sha256,
                "training_mask_sha256": context.train_mask_sha256,
                "validation_mask_sha256": context.validation_mask_sha256,
                "training_history": [
                    {
                        "update": update,
                        "reconstruction_mse": 0.1,
                        "forecast_mse": 0.2,
                        "loss": _training_loss_float32(0.1, 0.2),
                        "preclip_gradient_norm": 1.0,
                    }
                    for update in range(1, 129)
                ],
                "validation_cycles": cycles,
                "validation": validation_aggregate,
            })
    current_source = source_manifest()
    result = {
        "schema": "autorole.n0-uci-proxy-quality-screen.result",
        "screen_id": config["screen_id"],
        "classification": config["classification"],
        "config_raw_sha256": build_dry_plan()["config_raw_sha256"],
        "config_semantic_sha256": build_dry_plan()["config_semantic_sha256"],
        "resource_screen_sha256": resource_sha,
        "resource_static_projection_sha256": resource_projection_sha,
        "data_evidence": dict(data.evidence),
        "environment": validation._environment(),
        "source_closure": current_source,
        "source_closure_sha256": __import__("hashlib").sha256(
            __import__("autorole.train.n0_uci_proxy_contract", fromlist=["canonical_bytes"])
            .canonical_bytes(current_source)
        ).hexdigest(),
        "protocol": {
            "training": config["training"],
            "evaluation": config["evaluation"],
            "model_boundary": config["model_boundary"],
        },
        "rows": run_rows,
        "provisional_family_shortlist": select_family_shortlist(run_rows, 0.02),
        "test_metrics_computed": False,
        "claims_denied": config["claims_denied"],
    }
    from autorole.train.n0_uci_proxy_contract import canonical_bytes
    import hashlib

    result["result_sha256"] = hashlib.sha256(canonical_bytes(result)).hexdigest()
    monkeypatch.setattr(validation, "_train_candidate", lambda candidate, seed, *_: next(
        copy.deepcopy(row) for row in run_rows
        if row["candidate_id"] == candidate and row["seed"] == seed
    ))
    assert validate_result(result)["result_sha256"] == result["result_sha256"]

    changed = copy.deepcopy(result)
    changed["rows"][0]["validation_cycles"][0]["primary"] = 0.5
    unsigned = {key: value for key, value in changed.items() if key != "result_sha256"}
    changed["result_sha256"] = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    with pytest.raises(ValueError, match="per-cycle primary"):
        validate_result(changed)

    changed = copy.deepcopy(result)
    changed["provisional_family_shortlist"][0]["candidate_id"] = "gru_mlp_large"
    unsigned = {key: value for key, value in changed.items() if key != "result_sha256"}
    changed["result_sha256"] = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    with pytest.raises(ValueError, match="shortlist"):
        validate_result(changed)

    changed = copy.deepcopy(result)
    changed["rows"][0]["training_history"][0]["loss"] = (0.1 + 0.2) / 2.0
    unsigned = {key: value for key, value in changed.items() if key != "result_sha256"}
    changed["result_sha256"] = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    with pytest.raises(ValueError, match="training loss"):
        validate_result(changed)

    changed = copy.deepcopy(result)
    changed["rows"][0]["exact_shared_parameter_count"] = 8019.0
    unsigned = {key: value for key, value in changed.items() if key != "result_sha256"}
    changed["result_sha256"] = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    with pytest.raises(ValueError, match="exact nonnegative integers"):
        validate_result(changed)

    changed = copy.deepcopy(result)
    changed["protocol"]["training"]["early_stopping"] = 0
    unsigned = {key: value for key, value in changed.items() if key != "result_sha256"}
    changed["result_sha256"] = hashlib.sha256(canonical_bytes(unsigned)).hexdigest()
    with pytest.raises(ValueError, match="contract binding"):
        validate_result(changed)

    current_source = copy.deepcopy(result["source_closure"])
    calls = 0

    def drifting_source():
        nonlocal calls
        calls += 1
        if calls == 1:
            return copy.deepcopy(current_source)
        changed_source = copy.deepcopy(current_source)
        changed_source[0]["sha256"] = "f" * 64
        return changed_source

    monkeypatch.setattr(validation, "source_manifest", drifting_source)
    with pytest.raises(ValueError, match="changed during deterministic replay"):
        validate_result(result)


def test_production_validator_has_no_evidence_bypass_flags() -> None:
    assert tuple(inspect.signature(validate_result).parameters) == ("result",)
    with pytest.raises(TypeError):
        validate_result({}, recompute_training=False)  # type: ignore[call-arg]


def test_source_closure_contains_runner_data_model_validation_and_cli() -> None:
    paths = {row["path"] for row in source_manifest()}
    for expected in (
        "src/autorole/train/n0_uci_proxy_contract.py",
        "src/autorole/train/n0_uci_proxy_data.py",
        "src/autorole/train/n0_uci_proxy_model.py",
        "src/autorole/train/n0_uci_proxy_runner.py",
        "src/autorole/train/n0_uci_proxy_validation.py",
        "src/autorole/models/n0_candidates.py",
        "scripts/run_n0_uci_proxy_quality.py",
        "configs/experiments/n0_uci_proxy_quality_screen_v1.json",
    ):
        assert expected in paths


def test_cli_dry_run_is_write_free_and_rejects_output(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    command = [
        sys.executable, str(ROOT / "scripts" / "run_n0_uci_proxy_quality.py"),
        "--dry-run", "--out", str(output),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 2
    assert not output.exists()


def test_cli_rejects_symlink_output_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = ROOT / "scripts" / "run_n0_uci_proxy_quality.py"
    spec = importlib.util.spec_from_file_location("n0_uci_proxy_cli_test", script)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    fake_root, outside = tmp_path / "project", tmp_path / "outside"
    (fake_root / "runs" / "n0").mkdir(parents=True)
    outside.mkdir()
    (fake_root / "runs" / "n0" / "_exploratory").symlink_to(outside, target_is_directory=True)
    target = fake_root / "runs" / "n0" / "_exploratory" / cli.OUTPUT_NAME
    called = False

    def forbidden() -> dict[str, object]:
        nonlocal called
        called = True
        raise AssertionError("training must not start before output validation")

    monkeypatch.setattr(cli, "ROOT", fake_root)
    monkeypatch.setattr(cli, "OUTPUT_ROOT", fake_root / "runs" / "n0" / "_exploratory")
    monkeypatch.setattr(cli, "run_screen", forbidden)
    monkeypatch.setattr(sys, "argv", [str(script), "--out", str(target)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert called is False
    assert not (outside / cli.OUTPUT_NAME).exists()


def test_cli_rejects_parent_displacement_after_training_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = ROOT / "scripts" / "run_n0_uci_proxy_quality.py"
    spec = importlib.util.spec_from_file_location("n0_uci_proxy_cli_parent_test", script)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    fake_root = tmp_path / "project"
    fake_root.mkdir()
    monkeypatch.setattr(cli, "ROOT", fake_root)
    monkeypatch.setattr(cli, "OUTPUT_ROOT", fake_root / "runs" / "n0" / "_exploratory")
    target = cli.OUTPUT_ROOT / cli.OUTPUT_NAME
    parent_fd, name = cli._prepare_output(target)
    try:
        displaced = fake_root / "runs" / "n0" / "displaced"
        cli.OUTPUT_ROOT.rename(displaced)
        cli.OUTPUT_ROOT.mkdir()
        with pytest.raises(ValueError, match="parent changed"):
            cli._revalidate_output(parent_fd, name)
        assert not (displaced / name).exists()
        assert not (cli.OUTPUT_ROOT / name).exists()
    finally:
        __import__("os").close(parent_fd)
