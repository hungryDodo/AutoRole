"""Optional observed C-kernel factory; default policy execution stays Python."""
from __future__ import annotations
import hashlib
from pathlib import Path
from .gas_incremental import GasIncrementalLibrary
from .gas_caller_returns import ReturnBufferObserver

def validate_kernel_library(value):
    if value is not None and not isinstance(value, GasIncrementalLibrary):
        raise ValueError("kernel_library must be a loaded GasIncrementalLibrary or None")
    if value is not None: value.ensure_unchanged()
    return value

class _Observed:
    def __init__(self, runner, owner, kind, node): self._runner, self._owner, self._kind, self._node = runner, owner, kind, node
    def infer(self, q):
        call_ordinal = len(self._owner.calls)
        self._owner.return_observer.checkpoint("before_kernel", kind=self._kind, node=self._node,
                                               call_ordinal=call_ordinal)
        from .gas_joined_payloads import source_scope
        before = self._runner.counters
        with source_scope('kernel_call', ordinal=call_ordinal, kind=self._kind, node=self._node): out = self._runner.infer(q)
        after = self._runner.counters
        output_sha256 = hashlib.sha256(out.tobytes()).hexdigest()
        call = {"ordinal": call_ordinal, "kind": self._kind, "node": self._node,
            "input_sha256": hashlib.sha256(q.tobytes()).hexdigest(), "output_sha256": output_sha256,
            "input_c_contiguous": bool(q.flags.c_contiguous), "input_copy_bytes": 0 if q.flags.c_contiguous else 32,
            "counter_delta": {k: after[k] - before[k] for k in after if k != "persistent_state_bytes"}}
        if self._owner.observe_payload:
            call.update(payload_traffic=self._runner.payload_traffic, bridge_buffers=self._runner.bridge_buffers)
        self._owner.calls.append(call)
        self._owner.return_observer.watch(out, kind=self._kind, node=self._node,
                                          call_ordinal=call_ordinal, output_sha256=output_sha256)
        return out
    @property
    def counters(self): return self._runner.counters
    @property
    def state(self): return self._runner.state
    @property
    def outputs(self): return self._runner.outputs
    def reset(self): return self._runner.reset()

class KernelExecution:
    def __init__(self, library, mode):
        self.library, self.mode, self.calls, self.instances = validate_kernel_library(library), mode, [], []
        self.return_observer = ReturnBufferObserver()
        self.observe_payload = bool(getattr(library, "supports_payload_traffic", False))
    def affine(self, model, node): return self._make("affine", model, node)
    def mlp(self, model, node): return self._make("mlp", model, node)
    def _make(self, kind, model, node):
        from .gas_joined_payloads import source_scope
        with source_scope('kernel_setup', kind=kind, node=node):
            runner = getattr(self.library, kind)(model, observe_payload=True) if self.observe_payload else getattr(self.library, kind)(model)
        self.instances.append((kind, node, runner)); return _Observed(runner, self, kind, node)
    def record(self, digest):
        self.library.ensure_unchanged(); path = Path(self.library.path); cdll = self.library._cdll
        abi = {name: int(getattr(cdll, name)()) for name in ("gas_inc_affine_model_sizeof","gas_inc_affine_state_sizeof","gas_inc_affine_workspace_sizeof","gas_inc_mlp_model_sizeof","gas_inc_mlp_state_sizeof","gas_inc_mlp_workspace_sizeof","gas_inc_counters_sizeof","gas_inc_input_sizeof","gas_inc_output_sizeof")}
        if self.observe_payload: abi["gas_inc_payload_traffic_sizeof"] = int(cdll.gas_inc_payload_traffic_sizeof())
        workspace = sum(abi["gas_inc_affine_workspace_sizeof"] if k == "affine" else abi["gas_inc_mlp_workspace_sizeof"] for k, _, _ in self.instances)
        result = {"schema":"autorole.gas-kernel-execution.v1","backend":"c_fixed32","mode":self.mode,"input_feature_sha256":digest,
          "library":{"path":str(path),"sha256":self.library.sha256},"ctypes_abi_sizes":abi,
          "per_instance":[{"kind":k,"node":n,"counters":r.counters,"state":r.state,"call_count":sum(c["kind"]==k and c["node"]==n for c in self.calls)} for k,n,r in self.instances],
          "calls":self.calls,"workspace_bytes_total":workspace,
          "scope":"successful concrete C calls and caller workspaces only; caller input aliases actor codes only when input_c_contiguous is true",
          "excludes":"model/state/telemetry payloads, transient caller C output[10], returned NumPy output copy, bridge-private input copies, Python objects, stack, allocator and physical RAM"}
        if self.observe_payload:
            result.update(schema="autorole.gas-kernel-execution.v2",
                scope="successful concrete C calls, explicit C payload value accesses, named bridge arrays and caller workspaces",
                excludes="constructor/model-loading internals, actor return lifetimes, gate/codec/parser, telemetry, Python/NumPy internals, compiler stack and physical RAM")
        return result

    def caller_return_record(self, digest):
        return self.return_observer.record(mode=self.mode, input_feature_sha256=digest)

    def setup_record(self, digest):
        instances = []
        for kind, node, runner in self.instances:
            setup = runner.setup_record() if hasattr(runner, "setup_record") else None
            if setup is None:
                return None
            instances.append({"kind": kind, "node": node, "setup": setup})
        self.library.ensure_unchanged()
        return {"schema": "autorole.gas-kernel-setup-execution.v1", "mode": self.mode,
                "input_feature_sha256": digest,
                "library": {"path": str(self.library.path), "sha256": self.library.sha256},
                "per_instance": instances,
                "scope": "once-per-trial shared-kernel constructors at actual model/state/workspace sites",
                "excludes": "gate/frontend/receiver construction, host validation internals, raw parser, telemetry and physical RAM"}

__all__=["KernelExecution","validate_kernel_library"]
