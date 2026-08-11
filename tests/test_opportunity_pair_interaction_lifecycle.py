from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import autorole.train.opportunity_pair_interaction_lifecycle as lifecycle
import autorole.train.opportunity_selector_gate as selector
from autorole.data.opportunity import COLUMN_SCHEMA_SHA256, LABEL_LEGEND_SHA256
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import RUN_NAMES
from autorole.train.opportunity_pair_interaction_fit import (
    FROZEN_BILINEAR_FIT_PROTOCOL,
    fit_protocol_sha256,
)
from autorole.train.opportunity_pair_interaction_environment import (
    numeric_runtime_evidence,
)
from autorole.train.opportunity_pair_interaction_contract import (
    lifecycle_source_paths,
)
from autorole.train.opportunity_selector_model import schedule_sha256

NUMERIC_RUNTIME = numeric_runtime_evidence()

PASS_ACTION = "freeze_v3_candidate_for_constrained_marl_phase2"
FAIL_ACTION = "close_frozen_v3_family_and_opportunity_original_selector_route"
PUBLICATION_POLICY = {
    "threat_model": "single_writer_linkat_linearization_v1",
    "linearization_point": "no_replace_linkat_on_verified_canonical_parent_fd",
    "pre_linearization_guarantee": (
        "reject_temp_name_and_parent_or_intermediate_substitution"
    ),
    "post_linearization_same_uid_namespace_mutation": (
        "external_availability_mutation_not_return_time_guarantee"
    ),
    "consumer_validation": "reopen_canonical_path_and_verify_expected_sha256",
    "formal_operations_requirement": "no_concurrent_same_uid_namespace_mutator",
}

def _file(name: str) -> dict[str, object]:
    return {
        "path": f"/bound/{name}",
        "size_bytes": 1,
        "sha256": hashlib.sha256(name.encode()).hexdigest(),
    }

def _plan(tmp_path: Path, *, authorized: bool = True) -> dict:
    source_files = [{"path": "uv.lock", "size_bytes": 1, "sha256": "b" * 64}]
    plan = {
        "schema": lifecycle.PLAN_SCHEMA,
        "contract": {"sha256": "c" * 64, "contract_sha256": "d" * 64},
        "declared_inputs": lifecycle.declared_input_bindings(),
        "source_snapshot": {
            "schema": "autorole.source-snapshot-v1",
            "sha256": lifecycle.canonical_sha256(source_files),
            "file_count": 1,
            "files": source_files,
        },
        "dependency_lock": {"sha256": "b" * 64},
        "numeric_runtime": deepcopy(NUMERIC_RUNTIME),
        "access_policy": lifecycle.ACCESS_POLICY,
        "output": lifecycle.ONE_SHOT_POLICY["result_path"],
        "publication": deepcopy(PUBLICATION_POLICY),
        "one_shot": {
            "policy": deepcopy(lifecycle.ONE_SHOT_POLICY),
            "execution_identity": {
                "commit_sha": "4" * 40, "runner_id": lifecycle.FORMAL_RUNNER_ID,
                "working_tree_clean": authorized},
        },
        "binding_state": "frozen" if authorized else "design_only_pending_source_and_lifecycle_hashes",
        "execution_approval": lifecycle.PENDING_APPROVAL,
        "execute_authorized": authorized,
        "ready_to_execute": authorized,
    }
    if authorized:
        relative = "runs/opportunity/_exploratory/approvals/approved-plan.json"
        plan["execution_approval"] = deepcopy(lifecycle.REQUIRED_APPROVAL)
        document = {
            "schema": lifecycle.APPROVAL_SCHEMA,
            "approval_kind": "independent_review",
            "reviewer": "verified-human",
            "approved_plan": lifecycle.approval_payload(plan),
        }
        raw = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return plan


def _records() -> tuple[SimpleNamespace, ...]:
    return tuple(
        SimpleNamespace(
            subject=subject,
            run_name=name,
            source_sha256=lifecycle.FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP[
                f"S{subject}-{name}"
            ],
        )
        for subject in (1, 2)
        for name in RUN_NAMES
    )


def _data() -> SimpleNamespace:
    records = _records()
    data_members = lifecycle.official_data_members((1, 2))
    metadata_members = [
        "OpportunityUCIDataset/dataset/column_names.txt",
        "OpportunityUCIDataset/dataset/label_legend.txt",
    ]
    member_hashes = {
        member: row.source_sha256 for member, row in zip(data_members, records, strict=True)
    }
    member_hashes |= {
        metadata_members[0]: COLUMN_SCHEMA_SHA256,
        metadata_members[1]: LABEL_LEGEND_SHA256,
    }
    return SimpleNamespace(metadata={
        "gate_phase": "train_design",
        "allowed_subjects": [1, 2],
        "held_out_test_consulted": False,
        "source": {
            "data_members": data_members,
            "data_member_sha256": {
                Path(member).name: row.source_sha256
                for member, row in zip(data_members, records, strict=True)
            },
            "metadata_members": metadata_members,
            "metadata_member_sha256": {
                "column_names.txt": COLUMN_SCHEMA_SHA256,
                "label_legend.txt": LABEL_LEGEND_SHA256,
            },
            "opened_members": metadata_members + data_members,
            "opened_member_sha256": member_hashes,
        },
    })


def _group_names() -> list[str]:
    return [f"S{subject}-{name}" for subject in (1, 2) for name in RUN_NAMES]


def _membership() -> dict[str, dict[str, object]]:
    groups = _group_names()
    return {
        held: {
            "held_groups": [group for group in groups if group.endswith(f"-{held}")],
            "outer_fit_groups": [group for group in groups if not group.endswith(f"-{held}")],
            "inner_fit_groups": {
                teacher: [
                    group for group in groups
                    if not group.endswith(f"-{held}")
                    and not group.endswith(f"-{teacher}")
                ]
                for teacher in RUN_NAMES if teacher != held
            },
        }
        for held in RUN_NAMES
    }


def _fit_diagnostics(row_count: int) -> dict[str, object]:
    trace = [["spectral_initialization", 1.0]] + [
        [f"adam_epoch_{epoch}", 1.0] for epoch in range(1, 9)
    ]
    return {
        "protocol_sha256": fit_protocol_sha256(FROZEN_BILINEAR_FIT_PROTOCOL),
        "row_count": row_count,
        "zero_weighted_mse": 1.0,
        "spectral_weighted_mse": 1.0,
        "final_weighted_mse": 1.0,
        "best_weighted_mse": 1.0,
        "selected_stage": "zero_interaction",
        "optimizer_updates": 16,
        "weighted_mse_by_stage": trace,
        "feature_rms_sha256": "e" * 64,
    }


def _unbound(
    *, row_count: int = 5_400, learned_offset: float = 0.07,
    shift_retained: float = 0.0,
) -> dict:
    groups = _group_names()
    arms = tuple(selector.ARMS)
    schedule_arms = tuple(arm for arm in arms if arm != "local")
    schedules = {
        arm: {
            group: [
                [
                    (window % 6 if arm == "round_robin" else (window + target) % 6)
                    for target in range(5)
                ]
                for window in range(3)
            ]
            for group in groups
        }
        for arm in schedule_arms
    }
    for group in groups:
        schedules["train_static"][group] = [[target % 6 for target in range(5)]] * 3
    cells = []
    arm_offsets = {
        "local": 0.10,
        "train_static": 0.08,
        "round_robin": 0.09,
        "learned": learned_offset,
        "identity_only": 0.075,
        "clock_only": 0.076,
        "target_aware_oracle": 0.05,
    }
    for fold in RUN_NAMES:
        for subject in (1, 2):
            group = f"S{subject}-{fold}"
            group_index = groups.index(group)
            for target in range(5):
                cells.append({
                    "group": group,
                    "fold": fold,
                    "target": target,
                    "losses": {
                        arm: float(1.0 + group_index / 100 + target / 1000 + arm_offsets[arm])
                        for arm in arms
                    },
                })
    metrics_by_arm = {
        arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in arms
    }
    reference_arm = "train_static"
    reference = metrics_by_arm[reference_arm]
    gain = lambda arm: selector._relative_gain(reference, metrics_by_arm[arm])
    run_metrics = {
        group: {
            arm: float(np.mean([
                cell["losses"][arm] for cell in cells if cell["group"] == group
            ]))
            for arm in arms
        }
        for group in groups
    }
    fold_metrics = {
        fold: {
            arm: float(np.mean([
                cell["losses"][arm] for cell in cells if cell["fold"] == fold
            ]))
            for arm in arms
        }
        for fold in RUN_NAMES
    }
    learned = {group: np.asarray(values) for group, values in schedules["learned"].items()}
    changes = sum(int(np.count_nonzero(values[1:] != values[:-1])) for values in learned.values())
    opportunities = sum((len(values) - 1) * 5 for values in learned.values())
    learned_gain, oracle_gain = gain("learned"), gain("target_aware_oracle")
    requested_shift_gain = learned_gain * shift_retained
    shifted_loss = float(reference * (1.0 - requested_shift_gain))
    shift_loss_row = [shifted_loss] * 60
    shift_gain = selector._relative_gain(
        reference, float(np.mean(shift_loss_row))
    )
    shift_gains = [shift_gain] * 256
    shift_losses = [list(shift_loss_row) for _ in range(256)]
    shifted_schedules = [
        selector.run_local_schedule_shift(learned, seed=73 + replicate)
        for replicate in range(256)
    ]
    shifts = [offsets for _shifted, offsets in shifted_schedules]
    shift_hashes = [schedule_sha256(shifted) for shifted, _offsets in shifted_schedules]
    shift_p95 = shift_gain
    metrics = {
        "learned_relative_gain": learned_gain,
        "oracle_relative_gain": oracle_gain,
        "identity_only_relative_gain": gain("identity_only"),
        "clock_only_relative_gain": gain("clock_only"),
        "oracle_headroom_recovery_fraction": learned_gain / oracle_gain,
        "adjacent_pair_change_fraction": changes / opportunities,
        "gain_over_identity_only": learned_gain - gain("identity_only"),
        "gain_over_clock_only": learned_gain - gain("clock_only"),
        "schedule_shift_gain_p95": shift_p95,
        "gain_over_schedule_shift_p95": learned_gain - shift_p95,
        "schedule_shift_retained_positive_gain": float(
            max(0.0, shift_p95)
            / max(abs(learned_gain), np.finfo(float).eps)
        ),
    }
    counts = {
        **lifecycle.EXPECTED_COUNT_CONSTANTS,
        "fold_wins": sum(
            fold_metrics[fold]["learned"] < fold_metrics[fold][reference_arm]
            for fold in RUN_NAMES
        ),
        "run_wins": sum(
            row["learned"] < row[reference_arm] for row in run_metrics.values()
        ),
        "cell_wins": sum(
            cell["losses"]["learned"] < cell["losses"][reference_arm]
            for cell in cells
        ),
        "adjacent_changes": changes,
        "adjacent_change_opportunities": opportunities,
    }
    checks = lifecycle.evaluate_gate_checks(metrics, counts)
    passed = checks["all"]
    membership = _membership()
    pair_bias = {fold: np.zeros((5, 6), dtype=np.float64) for fold in RUN_NAMES}
    digest = hashlib.sha256(np.ascontiguousarray(np.zeros((5, 6)), dtype="<f8").tobytes()).hexdigest()
    provenance = {
        held: {
            "pair_bias_formula": "negative_outer_fit_nested_oof_group_macro_pair_loss",
            "outer_fit_groups": membership[held]["outer_fit_groups"],
            "inner_fit_groups": membership[held]["inner_fit_groups"],
            "bidder_class_weights_by_teacher": {
                teacher: {str(code): 1.0 for code in ML_BOTH_ARMS_CLASS_CODES}
                for teacher in RUN_NAMES if teacher != held
            },
            "row_order": "run_name_then_subject_then_window_then_target_then_canonical_pair",
            "fit_diagnostics_by_kind": {
                kind: _fit_diagnostics(row_count)
                for kind in ("local", "identity", "clock")
            },
        }
        for held in RUN_NAMES
    }
    return {
        "schema": "autorole.opportunity-pair-interaction-result.unbound.v3",
        "evidence_scope": "in_memory_s1_s2_nested_oof_pair_interaction_unbound_v3",
        "unbound_outcome": "PASS" if passed else "FAIL",
        "unbound_scope_action": PASS_ACTION if passed else FAIL_ACTION,
        "metrics_by_arm": metrics_by_arm,
        "metrics": metrics,
        "reference_arm": reference_arm,
        "counts": counts,
        "checks": checks,
        "cell_metrics": cells,
        "run_metrics": run_metrics,
        "fold_metrics": fold_metrics,
        "nested_membership": membership,
        "pair_bias_by_fold": {fold: values.tolist() for fold, values in pair_bias.items()},
        "training_provenance_by_fold": provenance,
        "schedule_pair_indices_by_arm": schedules,
        "schedule_sha256_by_arm": {
            arm: schedule_sha256({group: np.asarray(values) for group, values in by_group.items()})
            for arm, by_group in schedules.items()
        },
        "pair_index_contract_by_target": {
            str(target): [list(pair) for pair in reporter_pairs(target)]
            for target in range(5)
        },
        "learned_pair_occupancy_by_target": selector._occupancy(learned),
        "schedule_temporal_shift": {
            "seed": 73,
            "cell_order": [
                {"group": cell["group"], "fold": cell["fold"],
                 "target": cell["target"]}
                for cell in cells
            ],
            "per_cell_losses": shift_losses,
            "gains": shift_gains,
            "run_shifts": shifts,
            "schedule_sha256": shift_hashes,
            "input_state_was_shifted": False,
        },
        "hashes": {
            "input_trace_sha256": "a" * 64,
            "models": {
                "outer": {fold: "b" * 64 for fold in RUN_NAMES},
                "inner": {
                    fold: {teacher: "c" * 64 for teacher in RUN_NAMES if teacher != fold}
                    for fold in RUN_NAMES
                },
                "bilinear": {
                    fold: {kind: "d" * 64 for kind in ("local", "identity", "clock")}
                    for fold in RUN_NAMES
                },
                "pair_bias": {fold: digest for fold in RUN_NAMES},
            },
        },
        "budget": deepcopy(lifecycle.EXPECTED_BUDGET),
        "scientific_flags": deepcopy(lifecycle.EXPECTED_FLAGS),
    }


def test_real_dry_plan_is_unauthorized_and_does_not_touch_bound_inputs(monkeypatch) -> None:
    contract, provenance = lifecycle.load_contract(lifecycle.DEFAULT_CONTRACT)
    monkeypatch.setattr(lifecycle, "validate_execution_inputs", lambda *_: pytest.fail("inputs"))
    monkeypatch.setattr(lifecycle, "load_opportunity_gate_data", lambda **_: pytest.fail("loader"))
    first = lifecycle.build_dry_plan(contract, provenance)
    second = lifecycle.build_dry_plan(contract, provenance)
    assert first == second
    assert first["access_policy"] == lifecycle.ACCESS_POLICY
    assert first["execute_authorized"] is False
    assert first["ready_to_execute"] is False
    assert first["execution_approval"] == lifecycle.PENDING_APPROVAL
    assert first["publication"] == lifecycle.PUBLICATION_POLICY


def test_static_source_closure_covers_loaded_autorole_modules() -> None:
    script = """
import json
from pathlib import Path
import sys
import autorole.train.opportunity_pair_interaction_contract
import autorole.train.opportunity_pair_interaction_gate
import autorole.train.opportunity_pair_interaction_lifecycle
root = Path.cwd().resolve()
paths = set()
for name, module in sys.modules.items():
    origin = getattr(getattr(module, '__spec__', None), 'origin', None)
    if not name.startswith('autorole') or not origin:
        continue
    path = Path(origin).resolve()
    if path.is_relative_to(root) and path.suffix == '.py':
        paths.add(path.relative_to(root).as_posix())
print(json.dumps(sorted(paths)))
"""
    observed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = set(json.loads(observed.stdout))
    assert loaded - set(lifecycle_source_paths()) == set()


def test_self_consistent_numeric_module_omission_is_rejected(tmp_path: Path) -> None:
    plan = _plan(tmp_path, authorized=False)
    numeric = plan["numeric_runtime"]
    del numeric["numpy"]["modules"]["numpy.random._generator"]
    numeric["numpy"]["module_names"] = sorted(numeric["numpy"]["modules"])
    numeric["sha256"] = lifecycle.canonical_sha256(
        {key: value for key, value in numeric.items() if key != "sha256"}
    )
    with pytest.raises(ValueError, match="NumPy runtime closure"):
        lifecycle._validate_plan(plan)


def test_plan_binds_publication_threat_model(tmp_path: Path) -> None:
    plan = _plan(tmp_path, authorized=False)
    lifecycle._validate_plan(plan)
    plan["publication"]["threat_model"] = "unbounded_namespace_guarantee"
    with pytest.raises(ValueError, match="publication"):
        lifecycle._validate_plan(plan)


def test_unauthorized_execute_fails_before_inputs_or_loader(monkeypatch) -> None:
    plan = _plan(Path("/tmp"), authorized=False)
    monkeypatch.setattr(lifecycle, "build_dry_plan", lambda *_: plan)
    monkeypatch.setattr(lifecycle, "validate_execution_inputs", lambda *_: pytest.fail("inputs"))
    monkeypatch.setattr(lifecycle, "load_opportunity_gate_data", lambda **_: pytest.fail("loader"))
    with pytest.raises(ValueError, match="not authorized"):
        lifecycle._execute_gate({}, {}, expected_plan_sha256="a" * 64)


def test_authorized_synthetic_lifecycle_audits_members_and_publishes_once(
    monkeypatch, tmp_path: Path
) -> None:
    plan = _plan(tmp_path)
    approval_path = "runs/opportunity/_exploratory/approvals/approved-plan.json"
    approval = hashlib.sha256((tmp_path / approval_path).read_bytes()).hexdigest()
    monkeypatch.setattr(lifecycle, "ROOT", tmp_path)
    monkeypatch.setattr(lifecycle, "build_dry_plan", lambda *_: plan)
    monkeypatch.setattr(lifecycle, "repository_identity", lambda *args: deepcopy(
        plan["one_shot"]["execution_identity"]))
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *_, **__: {"verified": True}
    )
    calls: list[dict] = []
    monkeypatch.setattr(
        lifecycle,
        "load_opportunity_gate_data",
        lambda *args, **kwargs: calls.append(kwargs) or _data(),
    )
    monkeypatch.setattr(lifecycle, "_train_runs", lambda _: _records())
    monkeypatch.setattr(lifecycle, "run_opportunity_pair_interaction_gate", lambda _: _unbound())
    result = lifecycle._execute_gate(
        {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}, {},
        expected_plan_sha256=lifecycle.plan_sha256(plan),
        expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        approval_path=approval_path,
        expected_approval_sha256=approval,
        expected_commit_sha="4" * 40, runner_id=lifecycle.FORMAL_RUNNER_ID,
    )
    assert calls == [{"phase": "train_design"}]
    assert result["decision"] == FAIL_ACTION
    assert result["access_audit"]["subjects_opened"] == [1, 2]
    assert len(result["access_audit"]["opened_members"]) == 14
    assert all("/S3-" not in name and "/S4-" not in name for name in result["access_audit"]["opened_members"])
    with pytest.raises(ValueError, match="overwrite"):
        lifecycle._execute_gate(
            {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}, {},
            expected_plan_sha256=lifecycle.plan_sha256(plan),
            expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
            approval_path=approval_path,
            expected_approval_sha256=approval,
            expected_commit_sha="4" * 40, runner_id=lifecycle.FORMAL_RUNNER_ID,
        )


def test_strict_unbound_validation_rejects_row_budget_and_action_forgery() -> None:
    with pytest.raises(ValueError, match="5,400"):
        lifecycle.validate_unbound(_unbound(row_count=5_399), {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION})
    attacked = _unbound()
    attacked["budget"]["reporter_embedding_shared_weight_parameters"] = 123
    with pytest.raises(ValueError, match="budget"):
        lifecycle.validate_unbound(attacked, {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION})
    attacked = _unbound()
    attacked["unbound_scope_action"] = PASS_ACTION
    with pytest.raises(ValueError, match="inconsistent"):
        lifecycle.validate_unbound(attacked, {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION})
@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value["metrics_by_arm"].__setitem__("learned", 9.0),
        lambda value: value["cell_metrics"][0]["losses"].__setitem__("learned", 9.0),
        lambda value: value.__setitem__("reference_arm", "local"),
        lambda value: value["nested_membership"]["ADL1"]["held_groups"].append("S3-ADL1"),
        lambda value: value["schedule_pair_indices_by_arm"]["learned"]["S1-ADL1"][0].__setitem__(0, 5),
        lambda value: value["schedule_sha256_by_arm"].__setitem__("learned", "f" * 64),
        lambda value: value["pair_bias_by_fold"]["ADL1"][0].__setitem__(0, 1.0),
    ],
)
def test_unbound_nested_tampering_is_rejected(mutate) -> None:
    attacked = _unbound()
    mutate(attacked)
    with pytest.raises(ValueError, match="pair-interaction"):
        lifecycle.validate_unbound(
            attacked, {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}
        )


def test_actual_loader_audit_rejects_self_consistent_forged_or_extra_members() -> None:
    data = _data()
    records = _records()
    data.metadata["source"]["opened_members"].append(
        "OpportunityUCIDataset/dataset/S3-ADL1.dat"
    )
    with pytest.raises(ValueError, match="opened member"):
        lifecycle.loaded_access_audit(data, records)

    data = _data()
    forged = "f" * 64
    data.metadata["source"]["data_member_sha256"] = {
        key: forged for key in data.metadata["source"]["data_member_sha256"]
    }
    data.metadata["source"]["opened_member_sha256"] = {
        key: forged for key in data.metadata["source"]["opened_member_sha256"]
    }
    forged_records = tuple(
        SimpleNamespace(subject=row.subject, run_name=row.run_name, source_sha256=forged)
        for row in records
    )
    with pytest.raises(ValueError, match="frozen train manifest"):
        lifecycle.loaded_access_audit(data, forged_records)


def test_plan_and_approval_drift_fail_before_loader(monkeypatch, tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    approval_path = "runs/opportunity/_exploratory/approvals/approved-plan.json"
    approval = hashlib.sha256((tmp_path / approval_path).read_bytes()).hexdigest()
    monkeypatch.setattr(lifecycle, "ROOT", tmp_path)
    monkeypatch.setattr(lifecycle, "build_dry_plan", lambda *_: plan)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *_, **__: pytest.fail("inputs")
    )
    monkeypatch.setattr(lifecycle, "load_opportunity_gate_data", lambda **_: pytest.fail("loader"))
    with pytest.raises(ValueError, match="approved plan"):
        lifecycle._execute_gate(
            {}, {}, expected_plan_sha256="f" * 64,
            expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
            approval_path=approval_path,
            expected_approval_sha256=approval,
        )
    with pytest.raises(ValueError, match="source"):
        lifecycle._execute_gate(
            {}, {}, expected_plan_sha256=lifecycle.plan_sha256(plan),
            expected_source_snapshot_sha256="e" * 64,
            approval_path=approval_path,
            expected_approval_sha256=approval,
        )
    artifact = tmp_path / approval_path
    artifact.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="approval"):
        lifecycle._execute_gate(
            {}, {}, expected_plan_sha256=lifecycle.plan_sha256(plan),
            expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
            approval_path=approval_path,
            expected_approval_sha256=approval,
        )
