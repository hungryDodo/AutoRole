"""RED/GREEN tests for the bounded N0 UCI optimization/capacity follow-up."""

from __future__ import annotations

import copy
from hashlib import sha256
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from autorole.train.n0_uci_optimization_followup import (
    CONFIG_PATH,
    OUTPUT_NAME,
    PARENT_RESULT_PATH,
    audit_pairing_prerequisite,
    build_dry_plan,
    classify_family,
    load_config,
    load_parent_result,
    load_resource_binding,
    schedule,
    schedule_sha256,
    source_manifest,
    validate_config,
    validate_result,
)


ROOT = Path(__file__).resolve().parents[1]


def test_contract_is_exact_disabled_and_dry_plan_is_access_free(monkeypatch) -> None:
    import autorole.train.n0_uci_optimization_followup as module

    config = load_config()
    assert config["execution"] == {
        "execute_authorized": False,
        "formal_run_count": 18,
        "output_relative_path": f"runs/n0/_exploratory/{OUTPUT_NAME}",
        "publication": "root_anchored_create_once_after_pre_and_post_source_recheck",
    }
    assert config["candidate_ids"] == [
        "gru_mlp_base", "gru_mlp_large", "tcn_gru_base", "tcn_gru_large",
        "set_message_gru_base", "set_message_gru_large",
    ]
    assert config["training"]["seeds"] == [31, 47, 73]
    assert config["training"]["updates"] == 512
    assert config["evaluation"]["checkpoint_updates"] == [128, 256, 384, 512]
    monkeypatch.setattr(module, "load_parent_result", lambda: (_ for _ in ()).throw(AssertionError("parent opened")))
    monkeypatch.setattr(module, "load_resource_binding", lambda: (_ for _ in ()).throw(AssertionError("resource opened")))
    monkeypatch.setattr(module, "load_uci_proxy_cycles", lambda *_: (_ for _ in ()).throw(AssertionError("data opened")))
    plan = build_dry_plan()
    assert plan["dry_run"] is True and plan["execution_authorized"] is False
    assert plan["data_access"] is False and plan["parent_access"] is False
    assert plan["resource_access"] is False and plan["test_access"] is False


def test_contract_rejects_unknown_bool_and_resigned_drift(tmp_path: Path) -> None:
    original = load_config()
    attacks = []
    changed = copy.deepcopy(original); changed["training"]["updates"] = True; attacks.append(changed)
    changed = copy.deepcopy(original); changed["execution"]["execute_authorized"] = True; attacks.append(changed)
    changed = copy.deepcopy(original); changed["analysis"]["late_improvement_threshold"] = 0.02; attacks.append(changed)
    changed = copy.deepcopy(original); changed["unknown"] = 1; attacks.append(changed)
    for attack in attacks:
        with pytest.raises(ValueError):
            validate_config(attack)
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    duplicate = tmp_path / "config.json"
    duplicate.write_text(raw.replace('"schema_version": 1,', '"schema_version": 1, "schema_version": 1,'), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(duplicate, require_canonical=False)


def test_parent_and_resource_are_full_byte_bound() -> None:
    parent = load_parent_result()
    assert parent["schema"] == "autorole.n0-uci-proxy-quality-screen.result"
    assert parent["test_metrics_computed"] is False
    assert len(parent["rows"]) == 24
    resource_file_sha, projection_sha, resources = load_resource_binding()
    assert resource_file_sha == "66b4da04126bda8a88cf1e06b3ecbb4fe2b0953b16e0274e279ea171d25a1de8"
    assert len(projection_sha) == 64 and tuple(resources)[:2] == ("gru_mlp_micro", "gru_mlp_small")


def test_31_47_prefix_schedules_match_parent_and_seed_73_is_fixed() -> None:
    parent = load_parent_result()
    cycle_ids = tuple(f"cycle-{index}" for index in range(1705))
    # Parent schedule hashes are over real cycle IDs.  Recompute against the canonical loader
    # in the adjacent integration test; this unit test freezes prefix construction itself.
    for seed in (31, 47, 73):
        full = schedule(len(cycle_ids), 512, 16, seed)
        prefix = schedule(len(cycle_ids), 128, 16, seed)
        assert full.shape == (512, 16)
        assert full[:128].tolist() == prefix.tolist()
        assert schedule_sha256(full, cycle_ids) == schedule_sha256(full.clone(), cycle_ids)
    assert {row["seed"] for row in parent["rows"]} == {31, 47}


def test_canonical_pairing_audit_matches_parent_without_test_decode_or_labels(monkeypatch) -> None:
    import autorole.train.n0_uci_proxy_data as data_module

    opened: list[str] = []; decoded: list[str] = []
    original_open, original_decode = data_module.ZipFile.open, data_module._decode_observable_cycle

    def tracked_open(self, name, *args, **kwargs):
        opened.append(name.filename if hasattr(name, "filename") else str(name))
        return original_open(self, name, *args, **kwargs)

    def tracked_decode(value_raw, mask_raw, *, split):
        decoded.append(split)
        return original_decode(value_raw, mask_raw, split=split)

    monkeypatch.setattr(data_module.ZipFile, "open", tracked_open)
    monkeypatch.setattr(data_module, "_decode_observable_cycle", tracked_decode)
    audit = audit_pairing_prerequisite()
    assert [row["seed"] for row in audit["rows"]] == [31, 47, 73]
    assert all(row["candidate_ids_sharing_schedule_and_masks"] == load_config()["candidate_ids"] for row in audit["rows"])
    assert opened == ["x.npy", "mask.npy"]
    assert set(decoded) == {"train", "val"} and "test" not in decoded
    parent = load_parent_result()
    for seed in (31, 47):
        expected = {row["training_schedule_sha256"] for row in parent["rows"] if row["seed"] == seed}
        actual = next(row["parent_128_prefix_schedule_sha256"] for row in audit["rows"] if row["seed"] == seed)
        assert expected == {actual}


def _family_rows(*, late: float, base_primary: float, large_primary: float) -> list[dict[str, object]]:
    rows = []
    for candidate, primary in (("gru_mlp_base", base_primary), ("gru_mlp_large", large_primary)):
        for seed in (31, 47, 73):
            rows.append({
                "candidate_id": candidate,
                "family": "gru_mlp",
                "seed": seed,
                "primary_384": primary / (1.0 - late),
                "primary_512": primary,
                "late_validation_relative_improvement": late,
                "training_tail_relative_improvement": 0.005,
            })
    return rows


def test_family_rules_are_frozen_paired_and_never_cross_family() -> None:
    unresolved = classify_family("gru_mlp", _family_rows(late=0.0101, base_primary=1.0, large_primary=0.9))
    assert unresolved["status"] == "optimization_unresolved"
    assert unresolved["selected_candidate"] is None
    capacity = classify_family("gru_mlp", _family_rows(late=0.005, base_primary=1.0, large_primary=0.9))
    assert capacity["status"] == "capacity_extension_warranted"
    assert capacity["selected_candidate"] is None
    plateau = classify_family("gru_mlp", _family_rows(late=0.005, base_primary=1.0, large_primary=0.99))
    assert plateau["status"] == "smallest_plateau_candidate"
    assert plateau["selected_candidate"] == "gru_mlp_base"
    assert [row["seed"] for row in plateau["paired_seed_rows"]] == [31, 47, 73]
    with pytest.raises(ValueError):
        classify_family("gru_mlp", _family_rows(late=0.005, base_primary=1.0, large_primary=0.99)[:-1])


def test_source_closure_and_public_boundary_are_explicit() -> None:
    import autorole.train.n0_uci_optimization_followup as module
    import autorole.train.n0_uci_optimization_validation as validation

    paths = {row["path"] for row in source_manifest()}
    assert "src/autorole/train/n0_uci_optimization_followup.py" in paths
    assert "src/autorole/train/n0_uci_optimization_authority.py" in paths
    assert "configs/experiments/n0_uci_optimization_followup_authorized_v1.json" in paths
    assert "scripts/run_n0_uci_optimization_followup.py" in paths
    assert "configs/experiments/n0_uci_optimization_followup_v1.json" in paths
    assert tuple(inspect.signature(module.execute_followup).parameters) == ()
    assert tuple(inspect.signature(module.validate_result).parameters) == ("result",)
    assert tuple(inspect.signature(validation.validate_result).parameters) == ("result",)
    with pytest.raises(PermissionError, match="not independently authorized"):
        module.execute_followup()
    with pytest.raises(ValueError, match="schema changed"):
        validate_result({})


def test_versioned_authority_changes_exactly_one_leaf_and_binds_plan() -> None:
    from autorole.train.n0_uci_optimization_authority import (
        build_authorized_plan, load_authorized_config,
    )

    design, authorized = load_config(), load_authorized_config()
    assert design["execution"]["execute_authorized"] is False
    assert authorized["execution"]["execute_authorized"] is True
    authorized["execution"]["execute_authorized"] = False
    assert authorized == design
    plan = build_authorized_plan()
    assert plan["execution_authorized"] is True
    assert plan["training_executed"] is False and plan["output_created"] is False
    assert len(plan["design_config_raw_sha256"]) == 64
    assert len(plan["authorized_config_raw_sha256"]) == 64
    assert len(plan["authorization_basis_sha256"]) == 64


def test_authority_rejects_resigned_second_leaf_and_missing_file(tmp_path: Path, monkeypatch) -> None:
    import autorole.train.n0_uci_optimization_authority as authority

    changed = load_config()
    changed["execution"]["execute_authorized"] = True
    changed["training"]["updates"] = 513
    path = tmp_path / "authorized.json"
    raw = json.dumps(changed, indent=2).encode() + b"\n"
    path.write_bytes(raw)
    monkeypatch.setattr(authority, "AUTHORIZED_CONFIG_PATH", path)
    monkeypatch.setattr(authority, "EXPECTED_AUTHORIZED_RAW_SHA256", sha256(raw).hexdigest())
    monkeypatch.setattr(
        authority, "EXPECTED_AUTHORIZED_SEMANTIC_SHA256",
        sha256(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    )
    with pytest.raises(ValueError, match="more than the one approved execution leaf"):
        authority.load_authorized_config(path)
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(authority, "AUTHORIZED_CONFIG_PATH", missing)
    with pytest.raises(ValueError, match="unavailable"):
        authority.load_authorized_config(missing)


def test_ordinary_design_api_cannot_bypass_versioned_authority() -> None:
    import autorole.train.n0_uci_optimization_followup as module

    with pytest.raises(PermissionError, match="not independently authorized"):
        module.execute_followup()


def _fake_context(seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        prefix_schedule_sha=sha256(f"prefix-{seed}".encode()).hexdigest(),
        full_schedule_sha=sha256(f"full-{seed}".encode()).hexdigest(),
        train_mask_sha=sha256(f"train-mask-{seed}".encode()).hexdigest(),
        validation_mask_sha=sha256(b"validation-mask").hexdigest(),
    )


def _fake_run(candidate: str, seed: int) -> dict[str, object]:
    from autorole.models.n0_candidates import n0_candidate_specs

    spec = n0_candidate_specs()[candidate]
    context = _fake_context(seed)
    history = [{
        "update": update, "reconstruction_mse": float(update),
        "forecast_mse": float(update), "loss": float(update),
        "preclip_gradient_norm": 1.0,
    } for update in range(1, 513)]
    checkpoints = [{
        "update": update,
        "state_sha256": sha256(f"{candidate}-{seed}-state-{update}".encode()).hexdigest(),
        "validation_cycles": [{"cycle_id": "synthetic", "primary": float(update)}],
        "validation": {"primary": 1.0 / update},
    } for update in (128, 256, 384, 512)]
    p384, p512 = 1.0 / 384.0, 1.0 / 512.0
    initial = sha256(f"{candidate}-{seed}-initial".encode()).hexdigest()
    role = sha256(f"{candidate}-{seed}-role".encode()).hexdigest()
    return {
        "candidate_id": candidate, "family": spec.family, "tier": spec.tier,
        "seed": seed, "exact_shared_parameter_count": 1,
        "projected_int8_weight_bytes": 1,
        "full_mailbox_affine_macs_per_node_step": 1,
        "initial_state_sha256": initial,
        "final_state_sha256": checkpoints[-1]["state_sha256"],
        "role_action_initial_sha256": role, "role_action_final_sha256": role,
        "training_schedule_sha256": context.full_schedule_sha,
        "parent_128_prefix_schedule_sha256": context.prefix_schedule_sha,
        "training_mask_sha256": context.train_mask_sha,
        "validation_mask_sha256": context.validation_mask_sha,
        "training_history": history, "checkpoints": checkpoints,
        "primary_384": p384, "primary_512": p512,
        "late_validation_relative_improvement": (p384 - p512) / p384,
        "training_tail_early_mean_loss": 416.5,
        "training_tail_late_mean_loss": 480.5,
        "training_tail_relative_improvement": (416.5 - 480.5) / 416.5,
    }


def _install_synthetic_replay(monkeypatch):
    import autorole.train.n0_uci_optimization_validation as validation

    config = load_config()
    authoritative = {
        (candidate, seed): _fake_run(candidate, seed)
        for candidate in config["candidate_ids"] for seed in config["training"]["seeds"]
    }
    parent_template = load_parent_result()
    parent_rows = []
    for seed in (31, 47):
        context = _fake_context(seed)
        for candidate in config["candidate_ids"]:
            row = authoritative[(candidate, seed)]
            checkpoint = row["checkpoints"][0]
            parent_rows.append({
                "candidate_id": candidate, "seed": seed,
                "training_schedule_sha256": context.prefix_schedule_sha,
                "training_mask_sha256": context.train_mask_sha,
                "validation_mask_sha256": context.validation_mask_sha,
                "training_history": copy.deepcopy(row["training_history"][:128]),
                "initial_state_sha256": row["initial_state_sha256"],
                "final_state_sha256": checkpoint["state_sha256"],
                "role_action_initial_sha256": row["role_action_initial_sha256"],
                "validation_cycles": copy.deepcopy(checkpoint["validation_cycles"]),
                "validation": copy.deepcopy(checkpoint["validation"]),
            })
        for index in range(6):
            parent_rows.append({
                "candidate_id": f"unused-{index}", "seed": seed,
                "training_schedule_sha256": context.prefix_schedule_sha,
                "training_mask_sha256": context.train_mask_sha,
                "validation_mask_sha256": context.validation_mask_sha,
            })
    parent = {
        "rows": parent_rows, "protocol": parent_template["protocol"],
        "source_closure": [],
    }
    monkeypatch.setattr(validation, "load_parent_result", lambda: parent)
    monkeypatch.setattr(validation, "parent_source_manifest", lambda: [])
    monkeypatch.setattr(validation, "source_manifest", lambda: [])
    monkeypatch.setattr(
        validation, "load_resource_binding",
        lambda: ("a" * 64, "b" * 64, {candidate: {} for candidate in config["candidate_ids"]}),
    )
    monkeypatch.setattr(
        validation, "load_uci_proxy_cycles", lambda _: SimpleNamespace(evidence={}),
    )
    monkeypatch.setattr(validation, "_context", lambda _data, _config, seed: _fake_context(seed))
    monkeypatch.setattr(
        validation, "_train_candidate",
        lambda candidate, seed, *_: copy.deepcopy(authoritative[(candidate, seed)]),
    )
    rows = [
        copy.deepcopy(authoritative[(candidate, seed)])
        for candidate in config["candidate_ids"] for seed in config["training"]["seeds"]
    ]
    result = {
        "schema": "autorole.n0-uci-optimization-capacity-followup.result",
        "experiment_id": config["experiment_id"], "classification": config["classification"],
        "config_raw_sha256": validation.EXPECTED_CONFIG_RAW_SHA256,
        "config_semantic_sha256": validation.EXPECTED_CONFIG_SEMANTIC_SHA256,
        "authorized_config_raw_sha256": validation.EXPECTED_AUTHORIZED_RAW_SHA256,
        "authorized_config_semantic_sha256": validation.EXPECTED_AUTHORIZED_SEMANTIC_SHA256,
        "authorization_basis_sha256": validation.EXPECTED_AUTHORIZATION_BASIS_SHA256,
        "parent_result_file_sha256": validation.EXPECTED_PARENT_FILE_SHA256,
        "parent_result_sha256": validation.EXPECTED_PARENT_RESULT_SHA256,
        "resource_screen_file_sha256": "a" * 64,
        "resource_static_projection_sha256": "b" * 64,
        "data_evidence": {}, "environment": validation._environment(),
        "source_closure": [], "source_closure_sha256": sha256(b"[]").hexdigest(),
        "protocol": {key: config[key] for key in ("candidate_ids", "task", "training", "evaluation", "analysis")},
        "rows": rows,
        "family_analyses": [
            classify_family(family, [row for row in rows if row["family"] == family])
            for family in ("gru_mlp", "tcn_gru", "set_message_gru")
        ],
        "cross_family_winner_selected": False, "test_metrics_computed": False,
        "claims_denied": config["claims_denied"],
    }
    result["result_sha256"] = sha256(json.dumps(
        result, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()
    return result, parent


def _resign(result: dict[str, object]) -> None:
    unsigned = {key: value for key, value in result.items() if key != "result_sha256"}
    result["result_sha256"] = sha256(json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def test_public_validation_replays_and_rejects_fabricated_resigned_rows(monkeypatch) -> None:
    result, _ = _install_synthetic_replay(monkeypatch)
    assert validate_result(result)["rows"] == result["rows"]
    fabricated = copy.deepcopy(result)
    for row in fabricated["rows"]:
        row["final_state_sha256"] = "f" * 64
    _resign(fabricated)
    with pytest.raises(ValueError, match="optimization replay"):
        validate_result(fabricated)


def test_resigned_state_history_and_checkpoint_attacks_fail_replay(monkeypatch) -> None:
    result, _ = _install_synthetic_replay(monkeypatch)
    attacks = []
    changed = copy.deepcopy(result); changed["rows"][0]["final_state_sha256"] = "e" * 64; attacks.append(changed)
    changed = copy.deepcopy(result); changed["rows"][0]["training_history"][0]["loss"] = 99.0; attacks.append(changed)
    changed = copy.deepcopy(result); changed["rows"][0]["checkpoints"][0]["state_sha256"] = "d" * 64; attacks.append(changed)
    for attack in attacks:
        _resign(attack)
        with pytest.raises(ValueError, match="optimization replay"):
            validate_result(attack)


def test_parent_128_history_state_and_validation_prefix_are_mandatory(monkeypatch) -> None:
    result, parent = _install_synthetic_replay(monkeypatch)
    parent["rows"][0]["training_history"][0]["loss"] = 99.0
    with pytest.raises(ValueError, match="128-update prefix"):
        validate_result(result)


def _load_cli():
    path = ROOT / "scripts/run_n0_uci_optimization_followup.py"
    spec = importlib.util.spec_from_file_location("n0_uci_optimization_cli_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def test_cli_dry_is_write_free_and_execute_rejects_before_output_or_data(tmp_path: Path, monkeypatch, capsys) -> None:
    module, path = _load_cli()
    monkeypatch.setattr(module, "load_authorized_config", lambda: (_ for _ in ()).throw(PermissionError("authorization absent")))
    monkeypatch.setattr(module, "execute_authorized_followup", lambda: (_ for _ in ()).throw(AssertionError("training called")))
    monkeypatch.setattr(module, "_prepare_output", lambda *_: (_ for _ in ()).throw(AssertionError("output touched")))
    with pytest.raises(PermissionError, match="authorization absent"):
        module.main(["--execute", "--out", str(tmp_path / OUTPUT_NAME)])
    assert capsys.readouterr().out == ""
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(sys, "argv", [str(path), "--dry-run"])
    assert module.main(["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True


def test_output_parent_displacement_and_create_once(tmp_path: Path, monkeypatch) -> None:
    module, _ = _load_cli()
    root = tmp_path / "project"; root.mkdir()
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "OUTPUT_ROOT", root / "runs/n0/_exploratory")
    target = module.OUTPUT_ROOT / OUTPUT_NAME
    parent_fd, name = module._prepare_output(target)
    try:
        displaced = root / "runs/n0/displaced"
        module.OUTPUT_ROOT.rename(displaced); module.OUTPUT_ROOT.mkdir()
        with pytest.raises(ValueError, match="parent changed"):
            module._revalidate_output(parent_fd, name)
        assert not (displaced / name).exists() and not (module.OUTPUT_ROOT / name).exists()
    finally:
        os.close(parent_fd)
    parent_fd, name = module._prepare_output(target)
    try:
        module._write(parent_fd, name, "{}\n")
    finally:
        os.close(parent_fd)
    assert target.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        module._prepare_output(target)


def test_formal_result_is_absent() -> None:
    assert PARENT_RESULT_PATH.is_file()
    assert not (ROOT / f"runs/n0/_exploratory/{OUTPUT_NAME}").exists()
