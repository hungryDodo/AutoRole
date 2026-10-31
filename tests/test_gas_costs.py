"""Analytic source-free fixtures for gas typed-cost reporting."""
from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_costs import AXES, cost_report_from_rollout, validate_cost_report


def _rollout():
    return {
        "costs": {"policy_kernel": {
            "gate_macs": 30, "score_tx_application_bytes": 92, "score_rx_application_bytes": 92,
            "feedback_tx_application_bytes": 135, "feedback_rx_application_bytes": 135,
            "score_messages": 2, "feedback_messages": 9,
        }, "frontend_instrumentation": {
            "sensing_samples": 180, "decimal_parse_frontend_work": 180,
            "buffer_reads_bytes": 40, "buffer_writes_bytes": 60,
        }, "cost_coverage": {"complete": False}},
        "kernel_counters": {
            "cheap": {"macs": 20, "adds": 2, "comparisons": 9, "requantizations": 0,
                      "persistent_state_bytes": 72},
            "full": {"macs": 30, "adds": 3, "comparisons": 10, "requantizations": 32,
                     "persistent_state_bytes": 232},
        },
        "receiver_counters": {"score_rx_packets": 2, "score_rx_bytes": 92,
                              "feedback_tx_packets": 1, "feedback_tx_bytes": 15, "softmax_exp": 10},
        "node_feedback_counters": [{"feedback_rx_packets": 1, "feedback_rx_bytes": 15} for _ in range(9)],
    }


def test_derives_actual_kernel_and_wire_totals_but_stays_incomplete():
    report = cost_report_from_rollout(_rollout(), binding={"arm": "HELD_CONTEXT_H8:0", "seed": 0, "trial_id": "a"})
    assert tuple(report["axes"]) == AXES
    assert report["derived"] == {"local_macs": 80, "application_tx_bytes": 227,
                                  "feedback_tx_bytes": 135, "application_rx_bytes": 227, "messages": 11}
    assert report["gate_scalars"] == {"local_macs": 80, "application_tx_bytes": 227, "feedback_tx_bytes": 135}
    assert report["axes"]["buffer_reads_writes_bytes"]["value"] == 100
    assert report["axes"]["MACs"]["source_fields"] == ["kernel_counters.*.macs", "policy_kernel.gate_macs"]
    assert report["coverage"]["complete"] is False
    assert "model_bytes" in report["coverage"]["missing_required_components"]
    assert validate_cost_report(report)["derived"] == report["derived"]


@pytest.mark.parametrize("change", [
    lambda rollout: rollout["costs"]["policy_kernel"].__setitem__("score_tx_application_bytes", 91),
    lambda rollout: rollout["receiver_counters"].__setitem__("score_rx_bytes", 46),
    lambda rollout: rollout["node_feedback_counters"][0].__setitem__("feedback_rx_bytes", -1),
    lambda rollout: rollout["receiver_counters"].__setitem__("score_rx_packets", 1),
    lambda rollout: rollout["receiver_counters"].__setitem__("feedback_tx_bytes", 14),
])
def test_tampered_packet_identities_and_negative_counts_stop(change):
    rollout = _rollout(); change(rollout)
    with pytest.raises(ValueError):
        cost_report_from_rollout(rollout, binding={"arm": "FULL", "seed": 1, "trial_id": "x"})


def test_report_tampering_and_opaque_complete_boolean_stop():
    report = cost_report_from_rollout(_rollout(), binding={"arm": "FULL", "seed": 2, "trial_id": "x"})
    bad = deepcopy(report); bad["derived"]["local_macs"] += 1
    with pytest.raises(ValueError, match="does not match"):
        validate_cost_report(bad)
    bad = deepcopy(report); bad["coverage"]["complete"] = 0
    with pytest.raises(ValueError, match="does not match"):
        validate_cost_report(bad)
    bad = deepcopy(report); bad["gate_scalars"]["local_macs"] = 80.0
    with pytest.raises(ValueError):
        validate_cost_report(bad)
    bad = deepcopy(report); bad["coverage"]["complete"] = True
    with pytest.raises(ValueError, match="does not match"):
        validate_cost_report(bad)
    bad = deepcopy(report); bad["coverage"]["missing_required_components"].pop()
    with pytest.raises(ValueError, match="does not match"):
        validate_cost_report(bad)
    bad = deepcopy(report); bad["axes"]["MACs"]["source_fields"] = ["forged"]
    with pytest.raises(ValueError, match="does not match"):
        validate_cost_report(bad)
    bad = deepcopy(report); bad["raw_rollout_counters"]["policy_kernel"]["gate_macs"] += 1
    with pytest.raises(ValueError, match="does not match"):
        validate_cost_report(bad)
    opaque = _rollout(); opaque["costs"]["cost_coverage"]["complete"] = True
    with pytest.raises(ValueError, match="opaque"):
        cost_report_from_rollout(opaque, binding={"arm": "FULL", "seed": 0, "trial_id": "x"})


def test_binding_and_boolean_counts_are_not_accepted():
    with pytest.raises(ValueError):
        cost_report_from_rollout(_rollout(), binding={"arm": "FULL", "seed": True, "trial_id": "x"})
    with pytest.raises(ValueError):
        cost_report_from_rollout(_rollout(), binding={"arm": "FULL", "seed": 3, "trial_id": "x"})
    rollout = _rollout(); rollout["kernel_counters"]["cheap"]["macs"] = True
    with pytest.raises(ValueError):
        cost_report_from_rollout(rollout, binding={"arm": "FULL", "seed": 0, "trial_id": "x"})
    rollout = _rollout(); del rollout["kernel_counters"]["cheap"]["comparisons"]
    with pytest.raises(ValueError, match="partial"):
        cost_report_from_rollout(rollout, binding={"arm": "FULL", "seed": 0, "trial_id": "x"})


def test_runtime_memory_multiplicities_and_gate_MAC_identity_are_source_bound():
    import numpy as np
    from autorole.models.gas_policy import rollout_policy
    from autorole.models.gas_training import export, initialize
    cheap, full = [export(kind, initialize(kind, 0)["params"]) for kind in ("cheap", "full")]
    q = np.zeros((60, 9, 32), dtype=np.int8)
    for mode, kwargs, model_bytes, state_bytes in [("FULL", {}, 9*1536+16, 9*(232+19)+418),
                                                   ("BEST_STATIC", {"static_node":2}, 1536+16, 232+9*19+418)]:
        rollout = rollout_policy(q, cheap, full, mode=mode, **kwargs)
        report = cost_report_from_rollout(rollout, binding={"arm":mode,"seed":0,"trial_id":"generated"})
        assert report["schema"] == "autorole.gas-typed-cost-report.v2"
        assert report["axes"]["model_bytes"]["value"] == model_bytes
        assert report["axes"]["persistent_state_bytes"]["value"] == state_bytes
        assert not report["coverage"]["complete"]
        bad = deepcopy(rollout); bad["typed_policy_counters"]["gate_macs"] = 1
        with pytest.raises(ValueError, match="disagree"):
            cost_report_from_rollout(bad, binding=report["binding"])
        bad = deepcopy(rollout); bad["logical_memory"]["persistent_state_bytes_total"] += 1
        with pytest.raises(ValueError, match="totals disagree"):
            cost_report_from_rollout(bad, binding=report["binding"])


def test_aggregate_feedback_cannot_hide_redistributed_node_delivery():
    rollout = _rollout()
    rollout["node_feedback_counters"][0] = {"feedback_rx_packets": 0, "feedback_rx_bytes": 0}
    rollout["node_feedback_counters"][1] = {"feedback_rx_packets": 2, "feedback_rx_bytes": 30}
    with pytest.raises(ValueError, match="per-node"):
        cost_report_from_rollout(rollout, binding={"arm": "FULL", "seed": 0, "trial_id": "x"})
    rollout = _rollout(); rollout["kernel_counters"]["cheap"]["macs"] = np.bool_(True)
    with pytest.raises(ValueError):
        cost_report_from_rollout(rollout, binding={"arm": "FULL", "seed": 0, "trial_id": "x"})
    rollout = _rollout(); rollout["kernel_counters"]["cheap"]["macs"] = 20.0
    with pytest.raises(ValueError):
        cost_report_from_rollout(rollout, binding={"arm": "FULL", "seed": 0, "trial_id": "x"})
