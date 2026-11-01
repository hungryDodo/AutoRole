import numpy as np

from autorole.models.gas_gate import export_gate
from autorole.models.gas_policy import rollout_policy


def _models():
    cheap = {"W": np.zeros((32, 10), dtype=np.int8), "bias": np.arange(10, dtype=np.int32),
             "input_scale": 1 / 127, "weight_scale": 1 / 127, "dimension": 32, "n_classes": 10}
    full = {"W1": np.zeros((32, 1), dtype=np.int8), "b1": np.zeros(1, dtype=np.int32), "w1_scale": 6.0,
            "hidden_multiplier_q30": 1 << 30, "W2": np.zeros((1, 10), dtype=np.int8), "b2": np.arange(10, dtype=np.int32),
            "dimension": 32, "hidden": 1, "n_classes": 10, "output_scale": 1.0}
    return cheap, full


def test_context_h1_h8_delivery_counts_and_causal_future_perturbation():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    h1 = rollout_policy(q, cheap, full, mode="DIRECT_CONTEXT_H1", gate_model=gate, threshold=0)
    h8 = rollout_policy(q, cheap, full, mode="HELD_CONTEXT_H8", gate_model=gate, threshold=0)
    assert h1["costs"]["policy_kernel"]["feedback_messages"] == 60 * 9
    assert h8["costs"]["policy_kernel"]["feedback_messages"] == 8 * 9
    assert len(h1["terminal_feedback_deliveries"]) == 9
    assert not h8["terminal_feedback_deliveries"]
    assert sum(node["feedback_rx_bytes"] for node in h1["node_feedback_counters"]) == 60 * 9 * 15
    changed = q.copy(); changed[40:, 0, 0] = 127
    replay = rollout_policy(changed, cheap, full, mode="HELD_CONTEXT_H8", gate_model=gate, threshold=0)
    for tick in range(40):
        assert replay["ticks"][tick]["contexts"] == h8["ticks"][tick]["contexts"]


def test_local_cache_holds_report_but_pays_cheap_and_cost_coverage():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    result = rollout_policy(q, cheap, full, mode="LOCAL_CACHE", cache_threshold=64)
    assert result["ticks"][0]["report_count"] == 9
    assert all(row["report_count"] == 0 for row in result["ticks"][1:])
    assert result["kernel_counters"]["cheap"]["invocations"] == 9 * 60
    assert result["costs"]["policy_kernel"]["score_tx_application_bytes"] == 9 * 46
    assert not result["costs"]["cost_coverage"]["complete"]
    counters = result["typed_policy_counters"]
    # First tick refreshes each node.  Every later tick performs the 32-code
    # L1 scan, then returns its cached ten-int32 full output.
    assert counters["local_cache_refreshes"] == 9
    assert counters["local_cache_l1_subtracts"] == 59 * 9 * 32
    # The reduction starts at zero, so the 32 absolute differences produce
    # 32 accumulator additions; sign comparisons implement absolute value.
    assert counters["local_cache_l1_abs_sign_comparisons"] == 59 * 9 * 32
    assert counters["local_cache_l1_reduction_adds"] == 59 * 9 * 32
    assert counters["local_cache_threshold_comparisons"] == 60 * 9
    assert counters["local_cache_state_write_bytes"] == 9 * (32 + 40 + 1)
    assert counters["local_cache_state_read_bytes"] == 9 + 59 * 9 * (1 + 32 + 40)
    work = result["supplementary_policy_work"]
    assert work == {
        "schema": "autorole.gas-local-policy-work.v1",
        "mode": "LOCAL_CACHE",
        "input_feature_sha256": result["input_feature_sha256"],
        "configuration": {"cache_l1_threshold_i32": 64},
        "counters": {
            "local_cache_valid_comparisons": 60 * 9,
            "local_exit_tick_zero_comparisons": 0,
            "local_exit_age_subtracts": 0,
            "local_exit_age_clamp_comparisons": 0,
        },
        "first_full_tick_by_node": [21] * 9,
    }


def test_local_exit_supplementary_work_observes_existing_tick_age_branches():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    result = rollout_policy(q, cheap, full, mode="LOCAL_EXIT", local_gate_model=gate, local_threshold=-1)
    work = result["supplementary_policy_work"]
    assert work["schema"] == "autorole.gas-local-policy-work.v1"
    assert work["mode"] == "LOCAL_EXIT"
    assert work["input_feature_sha256"] == result["input_feature_sha256"]
    assert work["configuration"] == {"local_exit_threshold_i32": -1}
    assert work["first_full_tick_by_node"] == [21] * 9
    assert work["counters"] == {
        "local_cache_valid_comparisons": 0,
        "local_exit_tick_zero_comparisons": 60 * 9,
        "local_exit_age_subtracts": sum(80 - tick for tick in work["first_full_tick_by_node"]),
        "local_exit_age_clamp_comparisons": sum(80 - tick for tick in work["first_full_tick_by_node"]),
    }
    assert "supplementary_policy_work" not in rollout_policy(q, cheap, full, mode="CHEAP")


def test_policy_allocates_only_mode_consumed_state_and_reports_typed_memory():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    cheap_trace = rollout_policy(q, cheap, full, mode="CHEAP")
    full_trace = rollout_policy(q, cheap, full, mode="FULL")
    exit_trace = rollout_policy(q, cheap, full, mode="LOCAL_EXIT", local_gate_model=gate, local_threshold=0)
    for trace in (cheap_trace, full_trace, exit_trace):
        memory = trace["logical_memory"]
        assert memory["belief_state"] == {} and memory["multiplicities"]["belief"] == 0
        assert all(not any(value for value in row.values()) for row in trace["node_feedback_counters"])
    assert cheap_trace["logical_memory"]["model_static"]["cheap"]["components"]["W_i8"] == 32 * 10
    assert cheap_trace["logical_memory"]["policy_state"] == {}
    assert "full" not in cheap_trace["logical_memory"]["model_static"]
    assert exit_trace["logical_memory"]["policy_state"] == {"last_full_tick_u32": 4}
    assert "last_full_input_i8" not in exit_trace["logical_memory"]["policy_state"]


def test_best_static_memory_has_one_full_kernel_and_no_belief_state():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    memory = rollout_policy(q, cheap, full, mode="BEST_STATIC", static_node=0)["logical_memory"]
    assert memory["multiplicities"] == {"cheap": 0, "full": 1, "gate": 0, "belief": 0, "policy": 0}
    assert memory["belief_state"] == {}


def test_context_modes_allocate_canonical_belief_state_only_when_used():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    memory = rollout_policy(q, cheap, full, mode="HELD_CONTEXT_H8", gate_model=gate, threshold=0)["logical_memory"]
    assert memory["multiplicities"]["belief"] == 9
    assert sum(memory["belief_state"].values()) == 19


def test_runtime_buffers_hand_count_current_packet_pending_and_one_shot_lifetimes():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    cheap_trace = rollout_policy(q, cheap, full, mode="CHEAP")
    cheap_buffers = cheap_trace["runtime_buffer_record"]
    assert cheap_buffers["logical_highwater_bytes"] == 9 * 32 + 46
    assert cheap_buffers["per_tick"][0]["peak_components"] == {
        "current_q_row": 288, "receiver_prediction": 0,
        "pending_feedback_payload": 0, "retained_score_packets": 46}
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    h1 = rollout_policy(q, cheap, full, mode="DIRECT_CONTEXT_H1", gate_model=gate, threshold=0)
    assert h1["runtime_buffer_record"]["logical_highwater_bytes"] == 288 + 46
    assert h1["runtime_buffer_record"]["per_tick"][-1]["tick"] == 81
    one_shot = rollout_policy(q, cheap, full, mode="CONTEXT_ONLY")
    rows = one_shot["runtime_buffer_record"]["per_tick"]
    assert rows[0]["peak_bytes"] == 334
    assert all(row["peak_bytes"] == 170 for row in rows[1:])
    assert all(row["end_live_components"]["receiver_prediction"] == 170 for row in rows[:59])
    assert rows[-1]["end_live_components"]["receiver_prediction"] == 0
    assert one_shot["runtime_buffer_record"]["aliases_final_empty"]


def test_every_native_actor_mode_uses_canonical_wire_without_labels():
    cheap, full = _models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    arguments = {
        "FULL": {}, "CHEAP": {}, "BEST_STATIC": {"static_node": 2},
        "CONTEXT_ONLY": {}, "CONTEXT_ONLY_FULL": {}, "LOCAL_CACHE": {"cache_threshold": 0},
        "LOCAL_EXIT": {"local_gate_model": gate, "local_threshold": 0},
        "DIRECT_CONTEXT_H1": {"gate_model": gate, "threshold": 0},
        "HELD_CONTEXT_H8": {"gate_model": gate, "threshold": 0},
    }
    for mode, kwargs in arguments.items():
        trace = rollout_policy(q, cheap, full, mode=mode, **kwargs)
        assert len(trace["ticks"]) == 60 and trace["compiled_h8_twin"] is None
        from autorole.models.gas_costs import cost_report_from_rollout
        report = cost_report_from_rollout(trace, binding={"arm": mode, "seed": 0, "trial_id": "generated"})
        assert report["gate_scalars"]["local_macs"] == sum(
            part.get("macs", 0) for part in trace["kernel_counters"].values()) + trace["costs"]["policy_kernel"]["gate_macs"]
        assert report["derived"]["application_rx_bytes"] == report["derived"]["application_tx_bytes"]
        assert not report["coverage"]["complete"]
