"""Integration bindings distinguish cost records from unpaid context."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_evaluation import trial_metrics
from autorole.models.gas_gate import export_gate
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_training import export, initialize


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    if shutil.which("cc")is None:pytest.skip("C compiler unavailable")
    root=Path(__file__).resolve().parents[1];lib=tmp_path_factory.mktemp("host_payloads")/"combined.so"
    subprocess.run(["cc","-std=c11","-shared","-fPIC",str(root/"src/autorole/models/gas_incremental.c"),str(root/"src/autorole/models/gas_gate.c"),"-o",str(lib)],check=True,timeout=10)
    cheap=export("cheap",initialize("cheap",0)["params"]);full=export("full",initialize("full",0)["params"])
    gate=export_gate({"weights":np.linspace(-.01,.02,30),"bias":.001},fit_logit_max_abs_accumulator=100000)
    result={};library=load_gas_incremental(lib)
    for mode in ("HELD_CONTEXT_H8","LOCAL_EXIT"):
        bins=((s,{n:[["100"]*8 for _ in range(90)]for n in range(9)})for s in range(80))
        options={"local_gate_model":gate,"local_threshold":0}if mode=="LOCAL_EXIT"else{"gate_model":gate,"threshold":0}
        trace=rollout_streamed_policy(bins,cheap,full,mode=mode,kernel_library=library,**options)
        work=trial_metrics(np.stack([r["receiver_prediction"]["mean_logits"]for r in trace["ticks"]]),0,retain_work=True)["work_record"]
        result[mode]=cost_report_from_rollout(trace,binding={"arm":mode,"seed":0,"trial_id":"generated_host_payloads"},version=5,evaluation_record=work)
    return result


def test_real_cgate_and_codec_are_bound_without_completing_full_costs(reports):
    for report in reports.values():
        assert validate_cost_report(report)==report
        host=report["execution_buffer_summary"]["host_payloads"]
        assert host["gate_payload_traffic_bytes"]==540*336
        assert host["gate_workspace_reservations_bytes"]==270
        assert host["decoded_array_peak_bytes"]==40
        assert report["coverage"]["missing_required_components"]==["buffer_reads_writes_bytes","peak_live_buffers"]


def test_gate_rejects_changed_past_context_even_with_updated_input_hashes(reports):
    report=reports["HELD_CONTEXT_H8"]
    bad=deepcopy(report);call=bad["execution_buffers"]["gate"]["calls"][9]
    call["probability_codes_u8"][0]^=1
    p=np.asarray(call["probability_codes_u8"],dtype=np.uint8).tobytes()
    s=np.asarray(call["cheap_accumulators_i32"],dtype=np.int32).tobytes()
    call["probability_codes_sha256"]=hashlib.sha256(p).hexdigest()
    call["input_codes_sha256"]=hashlib.sha256(s+p).hexdigest()
    with pytest.raises(ValueError,match="paid past context"):validate_cost_report(bad)


def test_wire_packet_events_and_decoded_lifetimes_cannot_be_relabelled(reports):
    report=reports["HELD_CONTEXT_H8"]
    bad=deepcopy(report);bad["execution_buffers"]["wire"]["decoded_lifetimes"]["peak_live_payload_bytes"]=0
    with pytest.raises(ValueError):validate_cost_report(bad)
    bad=deepcopy(report);events=bad["execution_buffers"]["wire"]["decoded_lifetimes"]["events"]
    allocation=next(e for e in events if e["op"]=="allocate")
    release=next(e for e in events if e["op"]=="release"and e["token"]==allocation["token"])
    release["after_completed_calls"]=allocation["at_call_ordinal"]+1
    with pytest.raises(ValueError):validate_cost_report(bad)
    bad=deepcopy(report);bad["execution_buffers"]["wire"]["calls"][0]["events"].reverse()
    with pytest.raises(ValueError):validate_cost_report(bad)


def test_local_exit_rejects_conflicting_threshold_configuration(reports):
    bad=deepcopy(reports["LOCAL_EXIT"])
    bad["supplementary_policy_work"]["configuration"]["local_exit_threshold_i32"]+=1
    with pytest.raises(ValueError,match="threshold differs"):validate_cost_report(bad)
