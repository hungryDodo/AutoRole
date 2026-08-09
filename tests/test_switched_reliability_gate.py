from __future__ import annotations

from dataclasses import replace

import numpy as np

from autorole.train.switched_reliability_gate import (
    SwitchedReliabilityConfig,
    _evaluate,
    _fit_models,
    _fit_train_controls,
    _observability_audit,
    _top_pair,
    run_switched_reliability_gate,
)
from autorole.train.switched_reliability_model import (
    generate_reliability_split,
    reporter_nodes,
)
from autorole.train.switched_reliability_reporting import budget_report, scientific_flags


REJECTED_DESIGN_SPIKE_IDS = tuple(range(32, 48))


def _spike_inputs():
    config = SwitchedReliabilityConfig()
    train = generate_reliability_split(
        config.generator, "train", config.train_episode_ids
    )
    audit = _observability_audit(train, config)
    local, bidder, decoder, calibration = _fit_models(train, config)
    static, clock = _fit_train_controls(train, config)
    validation = generate_reliability_split(
        config.generator, "design_spike", REJECTED_DESIGN_SPIKE_IDS
    )
    fitted = (
        config,
        local,
        bidder,
        decoder,
        calibration,
        audit["train_ack_initialization"],
        static,
        clock,
    )
    return validation, fitted


def test_rejected_design_spike_exercises_complete_gate_path() -> None:
    validation, fitted = _spike_inputs()
    metrics, episodes, switch, schedules, diagnostics = _evaluate(
        validation, *fitted
    )
    assert len(episodes) == 16
    assert diagnostics["switch_windows"] == 48
    for arm, rows in schedules.items():
        assert len(rows) == 1024, arm
        assert all(len(row) == 5 for row in rows)
        counts = diagnostics["delivery_counts"][arm]
        assert counts["attempted"] == 2048
        assert counts["zero_delivery_steps"] + counts["one_delivery_steps"] + counts[
            "two_delivery_steps"
        ] == 1024
        assert len(diagnostics["delivery_trace_sha256"][arm]) == 64
    hidden_rows = schedules["hidden_oracle"]
    for episode_index, episode in enumerate(validation):
        candidates = reporter_nodes(episode.local.target_node)
        for age in range(64):
            row = hidden_rows[episode_index * 64 + age]
            expected = tuple(
                sorted(
                    node
                    for slot, node in enumerate(candidates)
                    if episode.private.hidden_good[64 + age, slot]
                )
            )
            assert tuple(row[3:5]) == expected
    for row in (*metrics.values(), *switch.values()):
        assert np.isfinite(row["macro_rmse"])


def test_private_validation_target_cannot_change_any_selector_schedule() -> None:
    validation, fitted = _spike_inputs()
    baseline = _evaluate(validation, *fitted)[3]
    changed = tuple(
        replace(
            episode,
            private=replace(
                episode.private,
                target_truth=np.full_like(episode.private.target_truth, 1e20),
            ),
        )
        for episode in validation
    )
    assert _evaluate(changed, *fitted)[3] == baseline


def test_current_heartbeat_cannot_change_current_selector_schedule() -> None:
    validation, fitted = _spike_inputs()
    baseline = _evaluate(validation, *fitted)[3]
    first = validation[0]
    heartbeat = first.local.heartbeat_success.copy()
    heartbeat[80] = ~heartbeat[80]
    changed_first = replace(
        first, local=replace(first.local, heartbeat_success=heartbeat)
    )
    changed = (changed_first, *validation[1:])
    mutated = _evaluate(changed, *fitted)[3]
    row = 80 - 64
    assert mutated["causal_ewma"][row] == baseline["causal_ewma"][row]
    assert mutated["learned"][row] == baseline["learned"][row]


def test_payload_outcome_changes_delivery_trace_not_selection_schedule() -> None:
    validation, fitted = _spike_inputs()
    baseline = _evaluate(validation, *fitted)
    first = validation[0]
    payload = first.private.payload_success.copy()
    payload[80, 0] = ~payload[80, 0]
    changed = (
        replace(first, private=replace(first.private, payload_success=payload)),
        *validation[1:],
    )
    mutated = _evaluate(changed, *fitted)
    assert mutated[3] == baseline[3]
    assert (
        mutated[4]["delivery_trace_sha256"]
        != baseline[4]["delivery_trace_sha256"]
    )


def test_budget_and_claim_metadata_do_not_assert_equal_actual_compute() -> None:
    budget = budget_report()
    flags = scientific_flags()
    assert budget["scope"] == (
        "common_communication_budget_and_selection_compute_ceiling_not_equal_actual_compute"
    )
    assert budget["local_is_lower_budget_information_reference"] is True
    assert flags["learned_teacher_train_privileged"] is True
    assert flags["teacher_deployable"] is False
    assert flags["task_credit_claim"] is False


def test_q7_ties_select_lower_reporter_ids() -> None:
    assert _top_pair((1, 2, 3, 4), np.asarray([10, 10, 10, 9])) == (1, 2)


def test_failed_train_observability_never_generates_validation(monkeypatch) -> None:
    import autorole.train.switched_reliability_gate as module

    original_generate = module.generate_reliability_split
    opened = []

    def guarded_generate(config, split, ids):
        opened.append(split)
        return original_generate(config, split, ids)

    monkeypatch.setattr(module, "generate_reliability_split", guarded_generate)
    monkeypatch.setattr(
        module,
        "_observability_audit",
        lambda episodes, config: {
            "single_prior_ack_auroc": 1.0,
            "causal_ewma_auroc": 0.0,
            "train_ack_initialization": 0.5,
        },
    )
    result = run_switched_reliability_gate(SwitchedReliabilityConfig())
    assert opened == ["train"]
    assert result["validation_generated"] is False
    assert result["unbound_outcome"] == "invalid_generator"
