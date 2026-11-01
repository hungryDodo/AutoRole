"""Analytic source-free fixtures for gas typed-cost reporting."""
from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_costs import AXES, cost_report_from_rollout, validate_cost_report


def test_prestimulus_costs_bind_only_twenty_bins_and_initialization_then_sixty_readouts():
    from autorole.data.gas_wire import encode_score
    from autorole.models.gas_deployment import rollout_streamed_policy
    from autorole.models.gas_training import initialize, export
    full = export("full", initialize("full", 0)["params"])
    bins = ((s, {node: [["100"]*8 for _ in range(90)] for node in range(9)}) for s in range(20))
    trace = rollout_streamed_policy(bins, None, full, mode="PRESTIMULUS_FULL")
    binding = {"arm": "PRESTIMULUS_FULL", "seed": 0, "trial_id": "generated_prestimulus"}
    report = cost_report_from_rollout(trace, binding=binding)
    assert report["axes"]["Sensing_samples"]["value"] == 20*90*9*8
    assert report["axes"]["MACs"]["value"] == 9*(32*32+32*10)
    assert report["axes"]["TX_application_bytes"]["value"] == 9*46
    assert report["axes"]["messages"]["value"] == 9
    assert report["axes"]["peak_live_buffers"]["value"] == 576
    assert len(report["raw_rollout_counters"]["buffer_schedule"]) == 61
    assert validate_cost_report(report) == report
    assert not report["coverage"]["complete"]
    mutations = [
        lambda t: t["initialization"].__setitem__("tick", 21),
        lambda t: t["initialization"]["score_messages"].__setitem__(0, encode_score(21, 0, 1, np.zeros(10, dtype=np.int32))),
        lambda t: t["frontend_record"].__setitem__("horizon_seconds", 21),
        lambda t: t["frontend_record"].__setitem__("readout_ticks", [21]),
        lambda t: t["frontend_record"]["wrapper_payload_record"]["per_readout"][0].__setitem__("tick", 21),
        lambda t: t["runtime_buffer_record"]["per_tick"].pop(0),
        lambda t: t["ticks"].pop(),
    ]
    for mutate in mutations:
        bad = deepcopy(trace); mutate(bad)
        with pytest.raises(ValueError):
            cost_report_from_rollout(bad, binding=binding)


def test_wrapper_payload_traffic_peak_and_tamper_guards_are_source_bound():
    from autorole.models.gas_deployment import rollout_streamed_policy
    from autorole.models.gas_training import initialize, export
    cheap = export("cheap", initialize("cheap", 0)["params"])
    full = export("full", initialize("full", 0)["params"])
    bins = ((s, {node: [["100"]*8 for _ in range(90)] for node in range(9)}) for s in range(21))
    trace = rollout_streamed_policy(bins, cheap, full, mode="CONTEXT_ONLY")
    binding = {"arm": "CONTEXT_ONLY", "seed": 0, "trial_id": "generated_wrapper"}
    report = cost_report_from_rollout(trace, binding=binding)
    legacy = deepcopy(trace)
    del legacy["frontend_record"]["wrapper_payload_record"]
    old = cost_report_from_rollout(legacy, binding=binding)
    assert report["axes"]["buffer_reads_writes_bytes"]["value"] - old["axes"]["buffer_reads_writes_bytes"]["value"] == 288+288+288
    assert report["axes"]["peak_live_buffers"]["value"] == 576
    assert old["axes"]["peak_live_buffers"]["value"] == 334
    assert report["gate_scalars"] == old["gate_scalars"]
    assert not report["coverage"]["complete"]
    assert validate_cost_report(report) == report
    mutations = [
        lambda w: w["totals"].__setitem__("copy_read_bytes", 0),
        lambda w: w["totals"].__setitem__("logical_highwater_bytes", 288),
        lambda w: w.__setitem__("features_sha256", "0"*64),
        lambda w: w["per_readout"][0]["events"].reverse(),
        lambda w: w["per_readout"][0]["events"][0].__setitem__("node_id", True),
        lambda w: w["per_readout"][0].__setitem__("end_wrapper_owned_bytes", 32),
        lambda w: w["scope"].__setitem__("physical_memory_claim", True),
    ]
    for mutate in mutations:
        bad = deepcopy(trace)
        mutate(bad["frontend_record"]["wrapper_payload_record"])
        with pytest.raises(ValueError, match="wrapper"):
            cost_report_from_rollout(bad, binding=binding)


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
    for mode, kwargs, model_bytes, state_bytes in [("FULL", {}, 9*1516+16, 9*232+418),
                                                   ("BEST_STATIC", {"static_node":2}, 1516+16, 232+418)]:
        rollout = rollout_policy(q, cheap, full, mode=mode, **kwargs)
        report = cost_report_from_rollout(rollout, binding={"arm":mode,"seed":0,"trial_id":"generated"})
        assert report["schema"] == "autorole.gas-typed-cost-report.v4"
        assert report["axes"]["model_bytes"]["value"] == model_bytes
        assert report["axes"]["persistent_state_bytes"]["value"] == state_bytes
        assert not report["coverage"]["complete"]
        bad = deepcopy(rollout); bad["typed_policy_counters"]["gate_macs"] = 1
        with pytest.raises(ValueError, match="disagree"):
            cost_report_from_rollout(bad, binding=report["binding"])
        bad = deepcopy(rollout); bad["logical_memory"]["persistent_state_bytes_total"] += 1
        with pytest.raises(ValueError, match="totals disagree"):
            cost_report_from_rollout(bad, binding=report["binding"])
        bad = deepcopy(rollout)
        bad["logical_memory"]["model_static"]["full"]["node_runtime_parameters"]["total_bytes"] += 1
        with pytest.raises(ValueError):
            cost_report_from_rollout(bad, binding=report["binding"])
        bad = deepcopy(rollout)
        bad["logical_memory"]["model_static"]["full"]["export_host_receiver_metadata"]["components"]["output_scale_f64"] = 7
        with pytest.raises(ValueError):
            cost_report_from_rollout(bad, binding=report["binding"])


def test_node_runtime_payloads_are_separate_from_export_host_receiver_metadata():
    from autorole.models.gas_gate import export_gate
    from autorole.models.gas_policy_accounting import logical_memory_record, model_static_bytes
    from autorole.models.gas_training import export, initialize

    cheap, full = [export(kind, initialize(kind, 0)["params"]) for kind in ("cheap", "full")]
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=100000)
    records = {kind: model_static_bytes(model, kind) for kind, model in
               {"cheap": cheap, "full": full, "gate": gate}.items()}
    assert records["cheap"]["node_runtime_parameters"]["components"] == {"W_i8": 320, "bias_i32": 40}
    assert records["cheap"]["node_runtime_parameters"]["total_bytes"] == 360
    assert records["full"]["node_runtime_parameters"]["components"] == {
        "W1_i8": 1024, "b1_i32": 128, "W2_i8": 320, "b2_i32": 40,
        "hidden_multiplier_q30_i32": 4,
    }
    assert records["full"]["node_runtime_parameters"]["total_bytes"] == 1516
    assert records["gate"]["node_runtime_parameters"]["components"] == {
        "weights_i8": 30, "bias_i32": 4, "fit_logit_max_abs_accumulator_i32": 4,
    }
    assert records["gate"]["node_runtime_parameters"]["total_bytes"] == 38
    assert "output_scale_f64" in records["full"]["export_host_receiver_metadata"]["components"]
    assert records["full"]["node_runtime_parameters"]["consumer_symbols"]["hidden_multiplier_q30_i32"] == [
        "int8_incremental.IncrementalMLP.infer._multiplier", "int8_mlp.c:MODEL_HIDDEN_MULTIPLIER_Q30",
    ]
    for record in records.values():
        runtime = record["node_runtime_parameters"]["total_bytes"]
        metadata = record["export_host_receiver_metadata"]["total_bytes"]
        assert record["total_bytes"] == runtime + metadata == sum(record["components"].values())

    memory = logical_memory_record(cheap_model=cheap, full_model=full, gate_model=gate,
                                   needs_cheap=True, needs_full=True, mode="LOCAL_CACHE")
    assert memory["model_static_bytes_total"] == 9 * (360 + 1516 + 38)
    assert memory["runtime_configuration"] == {"gate_strict_threshold_i32": 4}
    assert memory["runtime_configuration_bytes_per_node"] == 4
    assert memory["runtime_configuration_bytes_total"] == 9*4
    assert memory["shared_model_metadata_bytes_total"] == 16+16+28
    assert memory["metadata_bytes_if_copied_per_node"] == 9*(16+16+28)
    assert memory["policy_state"] == {
        "last_full_input_i8": 32, "last_full_output_i32": 40, "valid_u8": 1,
    }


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
