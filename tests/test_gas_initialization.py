"""Focused source-site initialization record coverage."""
from copy import deepcopy
import hashlib
import numpy as np

from autorole.data.gas_streaming import GasStreamingFrontend
from autorole.data.gas_wire import CausalBeliefState, ReceiverCache
from autorole.models.gas_initialization import append_group, record
from autorole.models.gas_initialization_validation import validate_initializations


def _events(record, index=0):
    return record["resets"][index]["events"]


def test_frontend_initialization_separates_empty_capacity_from_writes():
    record = GasStreamingFrontend().initialization_record()
    assert record["owner"] == "GasStreamingFrontend"
    events = _events(record)
    assert [(row["field"], row["operation"], row["bytes"]) for row in events if row["operation"] == "capacity"] == [
        ("raw_tail_four_bins", "capacity", 264), ("feature_history_i8", "capacity", 32)]
    assert sum(row["bytes"] for row in events if row["operation"] == "write") == 135


def test_belief_initial_codes_copy_and_nullable_clock_are_separate_across_reset():
    belief = CausalBeliefState()
    belief.reset()
    record = belief.initialization_record()
    assert [row["origin"] for row in record["resets"]] == ["constructor", "reset"]
    events = _events(record)
    assert [(row["operation"], row["field"], row["bytes"]) for row in events[:3]] == [
        ("write", "initial_probability_codes_u8", 10), ("read", "initial_probability_codes_u8", 10),
        ("write", "codes_uint8", 10)]
    assert events[-1]["operation"] == "unresolved"


def test_receiver_scale_copy_is_constructor_only_and_reset_zeroes_arrays():
    cache = ReceiverCache([.25, .5])
    cache.reset()
    record = cache.initialization_record()
    first = _events(record)
    assert sum(row["bytes"] for row in first if row["field"] in {"acc_int32", "branch_uint8", "tick_uint32", "valid_uint8"}) == 414
    assert any(row["field"] == "branch_scales_float64" and row["operation"] == "write" for row in first)
    assert not any(row["field"] == "branch_scales_float64" for row in _events(record, 1))
    assert _events(record, 1)[-1]["operation"] == "unresolved"


def test_typed_snapshots_are_explicit_little_endian():
    row = next(row for row in _events(ReceiverCache([1.0, 2.0]).initialization_record())
               if row["field"] == "branch_scales_float64")
    assert row["dtype"] == "<f8"
    assert bytes.fromhex(row["snapshot_hex"]) == np.asarray([1.0, 2.0], dtype="<f8").tobytes()


def test_receiver_observes_original_scale_operand_without_destination_recopy(monkeypatch):
    from autorole.data import gas_wire
    copies = []
    class Operand(np.ndarray):
        def copy(self, *args, **kwargs):
            copies.append(self)
            return super().copy(*args, **kwargs)
    source = np.asarray([.25, .5], dtype=np.float64).view(Operand)
    monkeypatch.setattr(gas_wire, '_scale_vector', lambda value: source)
    cache = gas_wire.ReceiverCache([.25, .5])
    assert len(copies) == 1 and copies[0] is source
    events = cache.initialization_record()['resets'][0]['events']
    assert events[0]['snapshot_hex'] == source.astype('<f8', copy=False).tobytes().hex()
    assert events[1]['snapshot_hex'] == events[0]['snapshot_hex']


def _aggregate():
    local_groups = []
    append_group(local_groups, "LocalPolicyArrays", "constructor", 0, ())
    return {"schema": "autorole.gas-constructor-caller.v1", "mode": "FULL",
            "receiver": ReceiverCache([1., 2.]).initialization_record(), "beliefs": [], "gate": None,
            "local_policy": record("LocalPolicyArrays", local_groups),
            "frontends": [{"node": 0, "initialization": GasStreamingFrontend(emit_prestimulus=False).initialization_record()}]}


def test_validator_rejects_rehashed_values_capacity_and_source_tampering():
    aggregate = _aggregate()
    raw = {"mode": "FULL", "frontend_record": {"selected_nodes": [0]}}
    execution = {"wire": {"receiver_branch_scales_f64": [1., 2.]}}
    assert validate_initializations(aggregate, raw, execution)["frontend_instances"] == 1
    for mutate in (
            lambda value: value["receiver"]["resets"][0]["events"][3].__setitem__("bytes", 361),
            lambda value: value["frontends"][0]["initialization"]["resets"][0]["events"][0].__setitem__("source", "other.py"),
            lambda value: _rehashed_nonzero(value["receiver"]["resets"][0]["events"][3])):
        bad = deepcopy(aggregate); mutate(bad)
        try:
            validate_initializations(bad, raw, execution)
        except ValueError:
            pass
        else:
            raise AssertionError("tampered initialization evidence was accepted")


def _rehashed_nonzero(event):
    payload = b"\x01" + bytes(event["bytes"] - 1)
    event["snapshot_hex"] = payload.hex()
    event["sha256"] = hashlib.sha256(payload).hexdigest()
