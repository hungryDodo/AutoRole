"""Fixed budget and claim metadata for the switched-reliability gate."""

from __future__ import annotations


def budget_report() -> dict:
    return {
        "routed_arms": [
            "train_static",
            "round_robin",
            "causal_ewma",
            "learned",
            "state_shuffle",
            "clock_only",
        ],
        "local_is_lower_budget_information_reference": True,
        "selection_compute_ceiling_per_candidate_macs": 70,
        "q7_bid_slots_reserved": 4,
        "heartbeat_attempts": 4,
        "delayed_ack_bits": 4,
        "selected_reporters_k": 2,
        "payload_attempts": 2,
        "payload_feature_scalars_attempted": 6,
        "decoder_forwards": 1,
        "retries": 0,
        "fallback_reporters": 0,
        "target_request_control_fields_per_burst": 2,
        "actual_selection_compute": {
            "train_static": "one_pair_lookup",
            "round_robin": "one_pair_lookup",
            "causal_ewma": "four_scalar_state_updates_and_rank",
            "learned": "four_70_feature_ridge_forwards_and_rank",
            "state_shuffle": "four_70_feature_ridge_forwards_and_rank",
            "clock_only": "one_pair_lookup",
        },
        "scope": "common_communication_budget_and_selection_compute_ceiling_not_equal_actual_compute",
    }


def scientific_flags() -> dict:
    return {
        "synthetic_mechanism_diagnostic": True,
        "learned_teacher_train_privileged": True,
        "teacher_deployable": False,
        "task_credit_claim": False,
        "real_graph_used": False,
        "autorole_parallel_env_used": False,
        "mailbox_runtime_used": False,
        "full_ctde_actor_used": False,
        "latency_retry_or_energy_modeled": False,
        "target_compute_and_radio_alive": True,
        "selector_uses_current_ack": False,
        "hidden_regime_visible_to_selector": False,
        "validation_target_visible_to_selector": False,
        "state_shuffle_noncausal": True,
        "hidden_oracle_deployable": False,
        "test_namespace_instantiated": False,
        "energy_equality_claim": False,
    }


__all__ = ["budget_report", "scientific_flags"]
