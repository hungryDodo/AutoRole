import gc
import hashlib

import numpy as np

from autorole.models.gas_caller_returns import ReturnBufferObserver
from autorole.models.gas_kernel_execution import _Observed


def _digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def test_weak_observer_releases_client_return_and_records_boundaries():
    observer = ReturnBufferObserver()
    output = np.zeros(10, dtype=np.int32)
    observer.watch(output, kind="affine", node=2, call_ordinal=7, output_sha256=_digest(output))
    observer.checkpoint("gate_input", tick=21, node=2)
    observer.checkpoint("score_encode", tick=21, node=2)
    assert observer.events[-1]["live_bytes"] == 40
    del output
    gc.collect()
    observer.checkpoint("receiver_ingest", tick=21, node=2)
    observer.checkpoint("receiver_fuse", tick=21)
    record = observer.record(mode="CHEAP", input_feature_sha256="a" * 64)
    assert record["totals"]["peak_live_bytes"] == 40
    assert record["totals"]["end_live_bytes"] == 0
    assert [event["event"] for event in record["events"]] == [
        "allocation", "checkpoint", "checkpoint", "release", "checkpoint", "checkpoint"]


def test_before_kernel_exposes_deliberately_retained_prior_output():
    class Runner:
        counters = {"invocations": 0, "persistent_state_bytes": 0}
        def infer(self, _q):
            self.counters = {"invocations": self.counters["invocations"] + 1, "persistent_state_bytes": 0}
            return np.zeros(10, dtype=np.int32)
    class Owner:
        def __init__(self):
            self.calls, self.observe_payload = [], False
            self.return_observer = ReturnBufferObserver()
    owner = Owner()
    observed = _Observed(Runner(), owner, "affine", 0)
    retained = observed.infer(np.zeros(32, dtype=np.int8))
    observed.infer(np.zeros(32, dtype=np.int8))
    before_second = [event for event in owner.return_observer.events
                     if event["event"] == "checkpoint" and event["checkpoint"] == "before_kernel"][1]
    assert before_second["live_token_ids"] == ["affine:0:0"]
    del retained
    gc.collect()
    assert owner.return_observer.record(mode="CHEAP", input_feature_sha256="b" * 64)["totals"]["end_live_bytes"] == 0
