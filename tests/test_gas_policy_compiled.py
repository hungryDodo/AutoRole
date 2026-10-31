import ast
from pathlib import Path

import numpy as np
import pytest

from autorole.models.gas_gate import export_gate
from autorole.models.gas_policy import rollout_policy
from autorole.models.gas_policy_compiled import rollout_compiled_h8
from autorole.models.gas_training import export, initialize
from autorole.models.gas_costs import cost_report_from_rollout


@pytest.mark.parametrize("threshold", [-10000, 0, 10000])
def test_independent_flattened_states_match_actions_bytes_predictions_and_known_counts(threshold):
    q = np.random.default_rng(721).integers(-127, 128, (60, 9, 32), dtype=np.int16).astype(np.int8)
    cheap = export("cheap", initialize("cheap", 0)["params"])
    full = export("full", initialize("full", 0)["params"])
    gate = export_gate({"weights": np.linspace(-.01, .02, 30), "bias": .001}, fit_logit_max_abs_accumulator=100000)
    a = rollout_policy(q, cheap, full, mode="HELD_CONTEXT_H8", gate_model=gate, threshold=threshold)
    b = rollout_compiled_h8(q, cheap, full, gate_model=gate, threshold=threshold)
    for x, y in zip(a["ticks"], b["ticks"]):
        for key in ("tick", "contexts", "actions", "score_messages", "feedback_message", "report_count"):
            assert x[key] == y[key]
        for key in x["receiver_prediction"]:
            np.testing.assert_array_equal(x["receiver_prediction"][key], y["receiver_prediction"][key])
    for key in ("kernel_counters", "typed_policy_counters", "logical_memory", "runtime_buffer_record", "costs", "receiver_counters", "node_feedback_counters", "terminal_feedback_deliveries"):
        assert a[key] == b[key]
    assert a["costs"]["cost_coverage"]["complete"] is False
    binding = {"arm": f"HELD_CONTEXT_H8:{threshold}", "seed": 0, "trial_id": "generated"}
    assert cost_report_from_rollout(a, binding=binding) == cost_report_from_rollout(b, binding=binding)


def test_flattened_module_never_reinvokes_candidate_actor():
    source = Path(__file__).resolve().parents[1] / "src/autorole/models/gas_policy_compiled.py"
    tree = ast.parse(source.read_text())
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id == "rollout_policy" for node in ast.walk(tree))


def test_flattened_h8_emits_the_complete_normalized_belief_counter_schema():
    q = np.zeros((60, 9, 32), dtype=np.int8)
    cheap = export("cheap", initialize("cheap", 0)["params"])
    full = export("full", initialize("full", 0)["params"])
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=100000)
    rollout = rollout_compiled_h8(q, cheap, full, gate_model=gate, threshold=0)
    node_counts = rollout["node_feedback_counters"]
    assert len(node_counts) == 9
    assert all(counts == node_counts[0] for counts in node_counts)
    assert node_counts[0] == {
        "feedback_rx_packets": 8, "feedback_rx_bytes": 120,
        "feedback_decode_fields": 96, "belief_state_writes": 120,
        "belief_receive_calls": 8, "belief_before_decision_calls": 60,
        "belief_timestamp_comparisons": 141, "belief_valid_checks": 68,
        "belief_age_subtracts": 59, "belief_age_clamps": 59,
        "belief_codes_copied_bytes": 680,
        "belief_declared_state_read_bytes": 1200,
        "belief_declared_state_write_bytes": 392,
        "belief_caller_copy_bytes": 600,
        "belief_last_decision_clock_updates": 68,
    }
