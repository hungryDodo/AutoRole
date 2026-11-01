from copy import deepcopy
from pathlib import Path
import shutil, subprocess

import numpy as np
import pytest

from autorole.models.gas_gate import export_gate
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_policy import rollout_policy
from autorole.models.gas_policy_compiled import rollout_compiled_h8
from autorole.models.gas_prestimulus import rollout_prestimulus_full
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report
from autorole.models.gas_evaluation import trial_metrics

@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if shutil.which("cc") is None: pytest.skip("C compiler unavailable")
    root=Path(__file__).resolve().parents[1]; out=tmp_path_factory.mktemp("kernel")/"libgas_incremental.so"
    subprocess.run(["cc","-std=c11","-shared","-fPIC",str(root/"src/autorole/models/gas_incremental.c"),"-o",str(out)],check=True,timeout=10)
    return load_gas_incremental(out)

def _models():
    cheap={"W":np.zeros((32,10),dtype=np.int8),"bias":np.arange(10,dtype=np.int32),"input_scale":1/127,"weight_scale":1/127,"dimension":32,"n_classes":10}
    full={"W1":np.zeros((32,32),dtype=np.int8),"b1":np.zeros(32,dtype=np.int32),"w1_scale":6.,"hidden_multiplier_q30":1<<30,"W2":np.zeros((32,10),dtype=np.int8),"b2":np.arange(10,dtype=np.int32),"dimension":32,"hidden":32,"n_classes":10,"output_scale":1.}
    return cheap,full

def _strip(trace):
    value=deepcopy(trace); value.pop("kernel_execution_record",None); value.pop("receiver_buffer_execution_record",None)
    value.pop("gate_execution_record",None); value.pop("wire_buffer_execution_record",None)
    value.pop("caller_return_execution_record",None)
    value.pop("kernel_setup_execution_record",None)
    def plain(v):
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        if isinstance(v,dict): return {k:plain(x) for k,x in v.items()}
        if isinstance(v,list): return [plain(x) for x in v]
        return v
    return plain(value)

@pytest.mark.parametrize("mode,kwargs",[("FULL",{}),("CHEAP",{}),("BEST_STATIC",{"static_node":0}),("LOCAL_CACHE",{"cache_threshold":0}),("CONTEXT_ONLY",{}),("CONTEXT_ONLY_FULL",{})])
def test_optin_actor_matches_default_and_binds_real_calls(library,mode,kwargs):
    cheap,full=_models(); q=np.zeros((60,9,32),dtype=np.int8)
    plain=rollout_policy(q,cheap,full,mode=mode,**kwargs); actual=rollout_policy(q,cheap,full,mode=mode,kernel_library=library,**kwargs)
    assert "kernel_execution_record" not in plain and "receiver_buffer_execution_record" not in plain
    assert _strip(actual)==_strip(plain)
    record=actual["kernel_execution_record"]; assert record["backend"]=="c_fixed32" and record["input_feature_sha256"]==actual["input_feature_sha256"]
    assert [call["ordinal"] for call in record["calls"]]==list(range(len(record["calls"])))
    assert record["workspace_bytes_total"]==sum(80 if row["kind"]=="affine" else 368 for row in record["per_instance"])

def test_context_flat_and_prestimulus_optin(library):
    cheap,full=_models(); q=np.zeros((60,9,32),dtype=np.int8); gate=export_gate({"weights":np.zeros(30),"bias":0.},fit_logit_max_abs_accumulator=1)
    for mode,kwargs in (("LOCAL_EXIT",{"local_gate_model":gate,"local_threshold":0}),("DIRECT_CONTEXT_H1",{"gate_model":gate,"threshold":0}),("HELD_CONTEXT_H8",{"gate_model":gate,"threshold":0})):
        assert _strip(rollout_policy(q,cheap,full,mode=mode,kernel_library=library,**kwargs))==_strip(rollout_policy(q,cheap,full,mode=mode,**kwargs))
    assert _strip(rollout_compiled_h8(q,cheap,full,gate_model=gate,threshold=0,kernel_library=library))==_strip(rollout_compiled_h8(q,cheap,full,gate_model=gate,threshold=0))
    assert _strip(rollout_prestimulus_full(q[0],full,kernel_library=library))==_strip(rollout_prestimulus_full(q[0],full))

def test_invalid_library_stops_before_execution():
    cheap,full=_models(); q=np.zeros((60,9,32),dtype=np.int8)
    with pytest.raises(ValueError): rollout_policy(q,cheap,full,mode="CHEAP",kernel_library=object())


@pytest.mark.parametrize("mode", ["CONTEXT_ONLY", "FULL"])
def test_streamed_execution_buffers_extend_known_subtotals_and_reject_tampering(library, mode):
    cheap, full = _models()
    def bins():
        return ((s, {n: [["100"]*8 for _ in range(90)] for n in range(9)}) for s in range(21 if mode=="CONTEXT_ONLY" else 80))
    actual = rollout_streamed_policy(bins(), cheap, full, mode=mode, kernel_library=library)
    plain = rollout_streamed_policy(bins(), cheap, full, mode=mode)
    binding = {"arm":mode, "seed":0, "trial_id":"generated_buffers"}
    logits = np.stack([row["receiver_prediction"]["mean_logits"] for row in actual["ticks"]])
    work = trial_metrics(logits,0,retain_work=True)["work_record"]
    report = cost_report_from_rollout(actual,binding=binding,version=5,evaluation_record=work)
    baseline = cost_report_from_rollout(plain,binding=binding,version=5,evaluation_record=work)
    assert validate_cost_report(report) == report
    assert report["gate_scalars"] == baseline["gate_scalars"]
    calls = actual["kernel_execution_record"]["calls"]
    observed = sum(sum(call["payload_traffic"].values()) for call in calls)
    bridge_copies = 80 * len(calls)  # contiguous input: C40 read + returned40 write
    old_state = sum(c.get("state_read_bytes",0)+c.get("state_write_bytes",0) for c in actual["kernel_counters"].values())
    readouts = 1 if mode=="CONTEXT_ONLY" else 60
    # Each report adds encode86 + decode86 + decoded-ingest-read40 bytes.
    wire = 212 * 9 * readouts
    model_bytes, state_bytes, workspace_bytes = (360,72,80) if mode=="CONTEXT_ONLY" else (1516,232,368)
    setup = 9*(4*model_bytes+2*state_bytes+workspace_bytes)
    assert report["axes"]["buffer_reads_writes_bytes"]["value"] - baseline["axes"]["buffer_reads_writes_bytes"]["value"] == (426*9+1162)*readouts+observed+bridge_copies-old_state+wire+setup
    assert report["axes"]["peak_live_buffers"]["value"] == 9*(80 if mode=="CONTEXT_ONLY" else 368)+1512
    assert report["coverage"]["missing_required_components"] == ["buffer_reads_writes_bytes", "peak_live_buffers"]
    changes = [
        lambda r:r["execution_buffers"]["kernel"].__setitem__("workspace_bytes_total",0),
        # The validator binds terminal numerical hashes; all-call numerical
        # parity is established separately by the retained differential replay.
        lambda r:r["execution_buffers"]["kernel"]["calls"][-1].__setitem__("input_sha256","0"*64),
        lambda r:r["execution_buffers"]["kernel"]["calls"][0]["counter_delta"].__setitem__("invocations",0),
        lambda r:r["execution_buffers"]["kernel"]["calls"][0]["payload_traffic"].__setitem__("caller_output_write_bytes",0),
        lambda r:r["execution_buffers"]["kernel"]["calls"][0]["bridge_buffers"]["events"].reverse(),
        lambda r:r["execution_buffers"]["receiver"]["fusions"][0]["events"].reverse(),
        lambda r:r["execution_buffers"]["receiver"]["totals"].__setitem__("logical_read_bytes",0),
        lambda r:r["execution_buffers"]["kernel_action_schedule"][0].__setitem__("node",False),
        lambda r:r["execution_buffers"]["kernel_action_schedule"][0].__setitem__("tick",20),
    ]
    for change in changes:
        bad=deepcopy(report);change(bad)
        with pytest.raises(ValueError):validate_cost_report(bad)


def test_bad_stream_backend_does_not_consume_source():
    class Poison:
        def __iter__(self):raise AssertionError("source accessed before backend validation")
    cheap, full = _models()
    with pytest.raises(ValueError):rollout_streamed_policy(Poison(),cheap,full,mode="FULL",kernel_library=object())

def test_strided_actor_rows_are_attested_as_bridge_copies(library):
    cheap,full=_models(); backing=np.zeros((60,9,64),dtype=np.int8); q=backing[:,:,::2]
    plain=rollout_policy(q,cheap,full,mode="CHEAP"); actual=rollout_policy(q,cheap,full,mode="CHEAP",kernel_library=library)
    assert _strip(actual)==_strip(plain)
    assert all(not call["input_c_contiguous"] and call["input_copy_bytes"]==32 for call in actual["kernel_execution_record"]["calls"])

def test_mutated_loaded_artifact_stops_before_actor_execution(library,tmp_path):
    copied=tmp_path/"copy.so"; shutil.copy2(library.path,copied); changed=load_gas_incremental(copied)
    with copied.open("ab") as handle: handle.write(b"mutation")
    cheap,full=_models(); q=np.zeros((60,9,32),dtype=np.int8)
    with pytest.raises(RuntimeError,match="changed"):
        rollout_policy(q,cheap,full,mode="CHEAP",kernel_library=changed)
