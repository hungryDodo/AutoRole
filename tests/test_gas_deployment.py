import numpy as np
import pytest
from copy import deepcopy

from autorole.data.gas_streaming import GasStreamingFrontend
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_policy import rollout_policy
from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report


def _models():
    cheap = {"W": np.zeros((32, 10), dtype=np.int8), "bias": np.arange(10, dtype=np.int32),
             "input_scale": 1 / 127, "weight_scale": 1 / 127, "dimension": 32, "n_classes": 10}
    full = {"W1": np.zeros((32, 1), dtype=np.int8), "b1": np.zeros(1, dtype=np.int32), "w1_scale": 6.0,
            "hidden_multiplier_q30": 1 << 30, "W2": np.zeros((1, 10), dtype=np.int8), "b2": np.arange(10, dtype=np.int32),
            "dimension": 32, "hidden": 1, "n_classes": 10, "output_scale": 1.0}
    return cheap, full


def _bins():
    return [(second, {node: [[str(100 + second + channel) for channel in range(8)] for _ in range(90)]
                      for node in range(9)}) for second in range(80)]


def _q_from_bins(bins):
    front = [GasStreamingFrontend(emit_prestimulus=False) for _ in range(9)]
    rows = []
    for second, values in bins:
        row = np.zeros((9, 32), dtype=np.int8)
        for node in range(9):
            for sample in values[node]: front[node].consume_sample(sample)
            outcome = front[node].finish_second()
            if second >= 20: row[node] = outcome["q32"]
        if second >= 20: rows.append(row)
    return np.asarray(rows, dtype=np.int8)


class _NoFuture:
    def __init__(self, rows, limit): self.rows, self.limit, self.index = rows, limit, 0
    def __iter__(self): return self
    def __next__(self):
        if self.index >= self.limit: raise AssertionError("source advanced into an unread future bin")
        row = self.rows[self.index]; self.index += 1; return row


def test_streamed_actor_matches_ndarray_actions_messages_and_feature_digest():
    cheap, full = _models(); bins = _bins(); q = _q_from_bins(bins)
    array = rollout_policy(q, cheap, full, mode="CHEAP")
    streamed = rollout_streamed_policy(iter(bins), cheap, full, mode="CHEAP")
    for left, right in zip(array["ticks"], streamed["ticks"]):
        for key in ("actions", "score_messages", "feedback_message", "report_count"):
            assert left[key] == right[key]
    assert array["input_feature_sha256"] == streamed["input_feature_sha256"]
    assert streamed["frontend_record"]["features_sha256"] == streamed["input_feature_sha256"]


def test_context_only_reads_21_bins_and_never_fetches_future_source():
    cheap, full = _models(); source = _NoFuture(_bins(), 21)
    trace = rollout_streamed_policy(source, cheap, full, mode="CONTEXT_ONLY")
    record = trace["frontend_record"]
    assert source.index == 21 and record["readout_ticks"] == [21]
    assert set(record["consumed_bins_per_selected_node"].values()) == {21}
    assert all(row["counters"]["finished_seconds"] == 21 for row in record["per_node"].values())


def test_best_static_never_iterates_off_node_generators_and_invalid_bin_stops_before_use():
    cheap, full = _models()
    class Unread:
        def __iter__(self): raise AssertionError("off-node source was touched")
    rows = []
    for second in range(80):
        rows.append((second, {2: [["100"] * 8 for _ in range(90)], 0: Unread()}))
    trace = rollout_streamed_policy(iter(rows), cheap, full, mode="BEST_STATIC", static_node=2)
    assert trace["frontend_record"]["selected_nodes"] == [2]
    with pytest.raises(ValueError, match="ordered"):
        rollout_streamed_policy(iter([(1, {node: Unread() for node in range(9)})]), cheap, full, mode="CHEAP")
    with pytest.raises(ValueError, match="only for BEST_STATIC"):
        rollout_streamed_policy(iter(_bins()), cheap, full, mode="CHEAP", static_node=0)


def test_unequal_selected_sample_rows_stop_before_next_bin_or_model_readout():
    cheap, full = _models(); rows = _bins()
    rows[0][1][0].append(rows[0][1][0][-1])
    source = _NoFuture(rows, 1)
    with pytest.raises(ValueError, match="equal sample rows"):
        rollout_streamed_policy(source, cheap, full, mode="CHEAP")
    assert source.index == 1


@pytest.mark.parametrize("mode,kwargs,nodes,horizon", [
    ("CHEAP", {}, 9, 80), ("BEST_STATIC", {"static_node": 3}, 1, 80),
    ("CONTEXT_ONLY_FULL", {}, 9, 21),
])
def test_frontend_record_binds_actual_per_policy_counts(mode, kwargs, nodes, horizon):
    cheap, full = _models(); trace = rollout_streamed_policy(iter(_bins()), cheap, full, mode=mode, **kwargs)
    record = trace["frontend_record"]
    assert len(record["per_node"]) == nodes
    for node in record["per_node"].values():
        assert node["samples_per_bin"] == [90] * horizon
        assert node["counters"]["ratio_calls"] == 8 * (horizon - 17)
        assert node["counters"]["feature_output_writes_bytes"] == 32 * (horizon - 20)


def test_bound_cost_report_uses_execution_record_and_rejects_metadata_or_scalar_tampering():
    cheap, full = _models()
    trace = rollout_streamed_policy(_NoFuture(_bins(),21), cheap, full, mode="CONTEXT_ONLY")
    binding = {"arm":"CONTEXT_ONLY","seed":0,"trial_id":"generated"}
    report = cost_report_from_rollout(trace,binding=binding)
    assert report["axes"]["Sensing_samples"]["value"] == 9*21*90*8
    assert report["axes"]["Sensing_samples"]["complete"]
    assert not report["coverage"]["complete"]
    assert validate_cost_report(report) == report
    mutations = [lambda r:r["frontend_record"].__setitem__("horizon_seconds",80),
                 lambda r:r["frontend_record"]["totals"].__setitem__("samples",1),
                 lambda r:r["frontend_record"]["per_node"]["0"]["samples_per_bin"].__setitem__(0,91),
                 lambda r:r["frontend_record"].__setitem__("features_sha256","a"*64),
                 lambda r:r["frontend_record"]["units"].__setitem__("samples","sensor_ticks"),
                 lambda r:r["costs"]["frontend_instrumentation"].__setitem__("sensing_samples",1)]
    for change in mutations:
        bad = deepcopy(trace); change(bad)
        with pytest.raises(ValueError): cost_report_from_rollout(bad,binding=binding)


def test_consistently_renamed_static_frontend_cannot_rebind_the_actor_parameter():
    cheap, full = _models()
    trace = rollout_streamed_policy(_bins(),cheap,full,mode="BEST_STATIC",static_node=2)
    record = trace["frontend_record"]
    for field in ("per_node","per_node_counters","per_node_samples_per_bin","consumed_bins_per_selected_node"):
        record[field]["3"] = record[field].pop("2")
    record["selected_nodes"] = record["selected_node_ids"] = [3]
    record["static_node"] = 3
    with pytest.raises(ValueError,match="actor parameter"):
        cost_report_from_rollout(trace,binding={"arm":"BEST_STATIC","seed":0,"trial_id":"generated"})
