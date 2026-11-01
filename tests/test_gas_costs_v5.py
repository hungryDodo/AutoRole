from copy import deepcopy
import math

import numpy as np
import pytest

from autorole.models.gas_costs import AXES, cost_report_from_rollout, validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_evaluation import trial_metrics
from autorole.models.gas_gate import export_gate
from autorole.models.gas_training import initialize, export


@pytest.fixture(scope="module")
def traces():
    cheap = export("cheap", initialize("cheap", 0)["params"])
    full = export("full", initialize("full", 0)["params"])
    gate = export_gate({"weights": np.zeros(30), "bias": 0.0}, fit_logit_max_abs_accumulator=1)
    result = {}
    for mode, kwargs in (("CONTEXT_ONLY", {}), ("LOCAL_CACHE", {"cache_threshold": 64}),
                         ("LOCAL_EXIT", {"local_gate_model": gate, "local_threshold": -1})):
        bins = ((s, {node: [["100"]*8 for _ in range(90)] for node in range(9)}) for s in range(80))
        result[mode] = rollout_streamed_policy(bins, cheap, full, mode=mode, **kwargs)
    return result


def _binding(mode):
    return {"arm": mode, "seed": 0, "trial_id": "generated_v5"}


def _work(trace):
    logits = np.stack([row["receiver_prediction"]["mean_logits"] for row in trace["ticks"]])
    return trial_metrics(logits, 0, retain_work=True)["work_record"]


def test_v5_derives_each_axis_and_preserves_gate_scalars_without_false_memory_completion(traces):
    trace = traces["CONTEXT_ONLY"]
    old = cost_report_from_rollout(trace, binding=_binding("CONTEXT_ONLY"))
    new = cost_report_from_rollout(trace, binding=_binding("CONTEXT_ONLY"), version=5, evaluation_record=_work(trace))
    assert tuple(new["axes"]) == AXES and new["schema"].endswith("v5")
    assert new["gate_scalars"] == old["gate_scalars"] and new["derived"] == old["derived"]
    assert new["coverage"]["missing_required_components"] == ["buffer_reads_writes_bytes", "peak_live_buffers"]
    assert new["coverage"]["complete"] == all(axis["complete"] for axis in new["axes"].values())
    assert not new["coverage"]["complete"]
    assert new["axes"]["argmax"]["value"] == 60
    assert new["axes"]["lookups"]["value"] == 9
    assert new["axes"]["softmax_log_exp"]["value"] == 10+600+60
    assert new["axes"]["model_bytes"]["value"] == 9*360+16
    assert new["axes"]["persistent_state_bytes"]["value"] == 9*72+418+9*431+170
    assert new["axes"]["adds"]["components"]["offline_evaluator"]["shift_subtracts"] == 600
    assert validate_cost_report(new) == new and validate_cost_report(old) == old


def test_unexecuted_metrics_remain_missing_and_metrics_default_is_unchanged(traces):
    logits = np.zeros((60, 10))
    default = trial_metrics(logits, 0)
    recorded = trial_metrics(logits, 0, retain_work=True)
    work = recorded.pop("work_record")
    assert default == recorded and default["nll_nats"] == pytest.approx(math.log(10))
    assert work["domain"] == "offline_evaluator" and work["counters"]["argmax_calls"] == 60
    report = cost_report_from_rollout(traces["CONTEXT_ONLY"], binding=_binding("CONTEXT_ONLY"), version=5)
    assert not report["axes"]["argmax"]["complete"]
    assert "executed evaluator work" in report["axes"]["argmax"]["missing_components"]


def test_prediction_work_binding_and_derived_types_reject_tampering(traces):
    trace = traces["CONTEXT_ONLY"]
    report = cost_report_from_rollout(trace, binding=_binding("CONTEXT_ONLY"), version=5, evaluation_record=_work(trace))
    changes = [lambda r: r["coverage"].__setitem__("complete", 0),
               lambda r: r["axes"]["argmax"].__setitem__("value", 60.0),
               lambda r: r["evaluation_work"]["counters"].__setitem__("argmax_calls", 0),
               lambda r: r["axes"]["model_bytes"].__setitem__("complete", False)]
    for change in changes:
        bad = deepcopy(report); change(bad)
        with pytest.raises(ValueError): validate_cost_report(bad)
    changed = deepcopy(trace)
    changed["ticks"][0]["receiver_prediction"]["mean_logits"][0] += .5
    with pytest.raises(ValueError, match="prediction"):
        cost_report_from_rollout(changed, binding=_binding("CONTEXT_ONLY"), version=5, evaluation_record=_work(trace))


def test_local_guards_and_threshold_configuration_are_executed_and_bound(traces):
    for mode in ("LOCAL_CACHE", "LOCAL_EXIT"):
        trace = traces[mode]
        report = cost_report_from_rollout(trace, binding=_binding(mode), version=5, evaluation_record=_work(trace))
        assert validate_cost_report(report) == report
        assert sum(len(row["full_nodes"]) for row in report["local_action_schedule"]) == trace["kernel_counters"]["full"]["invocations"]
        if mode == "LOCAL_CACHE":
            assert report["axes"]["model_bytes"]["components"]["cache_threshold_i32_copies"] == 36
            assert report["supplementary_policy_work"]["counters"]["local_cache_valid_comparisons"] == 540
        else:
            assert report["axes"]["adds"]["components"]["local_exit_age_subtracts"] == 9*59
    bad = deepcopy(traces["LOCAL_EXIT"])
    bad["supplementary_policy_work"]["first_full_tick_by_node"] = [None]*9
    bad["supplementary_policy_work"]["counters"].update(local_exit_age_subtracts=0, local_exit_age_clamp_comparisons=0)
    with pytest.raises(ValueError, match="first full"):
        cost_report_from_rollout(bad, binding=_binding("LOCAL_EXIT"), version=5)


def test_lookup_identity_and_mode_bound_memory_prevent_consistent_understatement(traces):
    bad = deepcopy(traces["CONTEXT_ONLY"])
    bad["receiver_counters"]["branch_scale_metadata_read_bytes"] = 0
    with pytest.raises(ValueError, match="fusion"):
        cost_report_from_rollout(bad, binding=_binding("CONTEXT_ONLY"), version=5)
    bad = deepcopy(traces["LOCAL_CACHE"])
    memory = bad["logical_memory"]
    memory["multiplicities"]["full"] = 0
    memory["model_static_bytes_total"] = 9*360
    memory["metadata_bytes_if_copied_per_node"] = 9*16
    memory["persistent_state_bytes_total"] = 9*(72+73)
    # Legacy accepts internally consistent partial accounting; v5 checks the
    # required mode and allocated kernel states before completing these axes.
    assert cost_report_from_rollout(bad, binding=_binding("LOCAL_CACHE"))["coverage"]["complete"] is False
    with pytest.raises(ValueError, match="multiplicities"):
        cost_report_from_rollout(bad, binding=_binding("LOCAL_CACHE"), version=5)
