from __future__ import annotations
import importlib.util
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("paid_coordination", ROOT / "scripts/data/check_paid_coordination.py")
assert SPEC and SPEC.loader
paid = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(paid)

def test_exact_compiled_control_has_all_trajectory_and_cost_parity() -> None: assert paid.evaluate()["checks"]["exact_compilation"]
def test_role_label_copermutation_is_decoded_invariant_for_all_trajectories() -> None: assert paid.evaluate()["checks"]["role_label_copermutation_decoded_state"]
def test_dropped_peer_is_never_available_to_transition() -> None:
    trace = paid.run_trajectory(((0, 0), (0, 1)), ((1, 1), (0, 0)))
    assert trace["final_state"][0]["peer_bit"] == trace["final_state"][1]["peer_bit"] == 0
    assert any(row["active_count"] == 2 for row in trace["fast_steps"])
def test_all_delivered_is_correct_and_exactly_one_active() -> None:
    for contexts in paid.CONTEXTS: assert all(x["valid_task_success"] for x in paid.run_trajectory(contexts, ((1, 1), (1, 1)))["fast_steps"])
def test_bad_shapes_and_future_context_cannot_silently_change_prefix() -> None:
    with pytest.raises(ValueError): paid.run_trajectory((), ())
    with pytest.raises(ValueError): paid.run_trajectory(((0, 1),), ((1, 1),))
    left = paid.run_trajectory(((0, 1), (0, 0)), ((1, 1), (1, 1))); right = paid.run_trajectory(((0, 1), (1, 1)), ((1, 1), (0, 0)))
    assert left["fast_steps"][:2] == right["fast_steps"][:2]
def test_losses_retain_violations_and_no_info_keeps_paid_comm() -> None:
    trace = paid.run_trajectory(((0, 0), (0, 1)), ((1, 1), (0, 0))); assert any(not x["valid_task_success"] for x in trace["fast_steps"])
    cut = paid.run_trajectory(((0, 0), (0, 1)), ((1, 1), (1, 1)), controller="no_info")
    assert (cut["costs"]["tx_payload_bytes"], cut["costs"]["rx_listen_slots"], cut["costs"]["successful_receipts"]) == (4, 4, 4)
def test_memoryless_baseline_is_exhaustive_two_legal_half_success() -> None:
    result = paid.memoryless_baseline(); assert len(result["policies"]) == 16 and result["legal_policy_count"] == 2 and result["legal_successes"] == [0.5, 0.5]
def test_config_freezes_protocol_and_resource_caps() -> None:
    config = paid.yaml.safe_load((ROOT / "configs/tasks/paid_coordination_validity.yaml").read_text())
    assert paid.validate_config(config) == config
    config["payload_bytes_per_message"] = 2
    with pytest.raises(ValueError): paid.validate_config(config)

@pytest.mark.parametrize("controller", ["role", "compiled", "no_info"])
def test_unreceived_peer_value_never_crosses_controller_interface(monkeypatch, controller):
    name = "_named_transition" if controller == "role" else "_compiled_transition"
    original = getattr(paid, name)
    calls = []
    def guard(old, own, received, epoch, labels):
        assert received is None, "undelivered private data reached a controller"
        calls.append(epoch)
        return original(old, own, received, epoch, labels)
    monkeypatch.setattr(paid, name, guard)
    paid.run_trajectory(((1, 0), (0, 1)), ((0, 0), (0, 0)), controller=controller)
    assert calls == [0, 0, 1, 1]
