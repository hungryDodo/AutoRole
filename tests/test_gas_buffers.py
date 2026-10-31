from copy import deepcopy

import numpy as np
import pytest

from autorole.models.gas_buffers import RuntimeBufferTracker
from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report
from autorole.models.gas_policy import rollout_policy
from autorole.models.gas_training import export, initialize


def _trace(mode="CONTEXT_ONLY_FULL"):
    cheap,full=[export(kind,initialize(kind,0)["params"])for kind in ("cheap","full")]
    return rollout_policy(np.zeros((60,9,32),dtype=np.int8),cheap,full,mode=mode)


def test_alias_lifetime_deduplicates_payload_and_requires_release():
    tracker=RuntimeBufferTracker();tracker.begin_tick(21)
    tracker.set_count("receiver_prediction",1);tracker.alias("held_prediction","receiver_prediction")
    with pytest.raises(RuntimeError,match="alias"):tracker.set_count("receiver_prediction",0)
    tracker.end_tick()
    with pytest.raises(RuntimeError,match="aliases"):tracker.record(mode="CONTEXT_ONLY",selected_static_node=None)
    tracker.begin_tick(22);tracker.release_alias("held_prediction");tracker.set_count("receiver_prediction",0);tracker.end_tick()
    record=tracker.record(mode="CONTEXT_ONLY",selected_static_node=None)
    assert record["logical_highwater_bytes"]==170
    assert record["per_tick"][0]["peak_bytes"]==170
    assert record["per_tick"][1]["end_live_components"]["receiver_prediction"]==0


def test_ordered_events_peak_units_binding_and_trial_release_reject_tampering():
    trace=_trace();binding={"arm":"CONTEXT_ONLY_FULL","seed":0,"trial_id":"generated"}
    report=cost_report_from_rollout(trace,binding=binding)
    buffers=report["raw_rollout_counters"]["runtime_buffer_record"]
    assert report["axes"]["peak_live_buffers"]["value"]==334
    assert not report["axes"]["peak_live_buffers"]["complete"]
    assert buffers["per_tick"][0]["end_live_components"]["receiver_prediction"]==170
    assert not any(buffers["per_tick"][-1]["end_live_components"].values())
    changes=[lambda r:r["per_tick"][0]["events"].reverse(),
             lambda r:r["per_tick"][-1]["events"].pop(),
             lambda r:r["per_tick"][0].__setitem__("peak_bytes",333),
             lambda r:r["per_tick"][0]["events"][0].__setitem__("count",True),
             lambda r:r["trace_binding"].__setitem__("input_feature_sha256","a"*64)]
    for change in changes:
        invalid=deepcopy(report);change(invalid["raw_rollout_counters"]["runtime_buffer_record"])
        with pytest.raises(ValueError):validate_cost_report(invalid)
    assert validate_cost_report(report)==report
