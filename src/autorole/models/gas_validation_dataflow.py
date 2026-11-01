"""Accepted-path provenance checks for finite gas validation observations.

Arithmetic is deliberately left to :mod:`gas_validation_replay`.  This module
checks the distinct question: every non-root operand in an accepted validation
site is the immutable, named result of an earlier operation in that site.
"""
from __future__ import annotations

from collections.abc import Mapping

from .gas_validation_replay import _NAMES, _TEMPLATES


_SCHEMA = "autorole.gas-validation-payloads.v1"
_SITES = frozenset(_TEMPLATES)
_ARRAY_KINDS = frozenset(("array", "opaque_array"))
_INTRINSIC_OPS = frozenset(("equal", "less", "greater", "less_equal", "logical_or",
                            "isfinite", "absolute", "sum", "multiply", "add", "any", "all", "astype"))
_CONVENTIONS = {
    "path": "accepted returned calls only; arithmetic/result replay is separate",
    "array_identity": "intermediate array operand equals a named earlier result, including storage token and immutable snapshot",
    "roots": "only asarray operands may introduce external roots; external-root provenance is checked separately",
    "scalars": "intrinsic scalar constants/types are checked locally; external root provenance is not claimed",
}
# Array operands for every non-root event, by the event's ABI name.  Each
# entry names the exact preceding result(s), rather than permitting any prior
# array that happens to replay arithmetically.
_SOURCES = {
    "codes_minus128": ("codes",), "codes_any": ("codes_minus128",),
    "finite": ("scales",), "finite_all": ("finite",), "nonpositive": ("scales",), "nonpositive_any": ("nonpositive",),
    "range_low": ("probabilities",), "range_high": ("probabilities",), "range_or": ("range_low", "range_high"), "range_any": ("range_or",),
    "weights_minus128": ("weights",), "weights_any": ("weights_minus128",), "bias_i64": ("bias",), "bias_abs": ("bias_i64",),
    "weights_i64": ("weights",), "weights_abs": ("weights_i64",), "weights_sum": ("weights_abs",), "weights_scaled": ("weights_sum",),
    "bounds": ("bias_abs", "weights_scaled"), "bounds_greater": ("bounds",), "bounds_over": ("bounds_greater",),
    "weights_low": ("weights_raw",), "weights_low_any": ("weights_low",), "weights_high": ("weights_raw",), "weights_high_any": ("weights_high",),
    "weights_i64": ("weights_raw",), "weights_i8": ("weights_i64",), "bound_weights_i64": ("weights_i8",),
    "w1_minus128": ("w1",), "w1_any": ("w1_minus128",), "w2_minus128": ("w2",), "w2_any": ("w2_minus128",),
    "b1_i64": ("b1",), "b1_abs": ("b1_i64",), "w1_i64": ("w1",), "w1_abs": ("w1_i64",), "w1_sum": ("w1_abs",), "w1_scaled": ("w1_sum",),
    "layer1_bound": ("b1_abs", "w1_scaled"), "b2_i64": ("b2",), "b2_abs": ("b2_i64",), "w2_i64": ("w2",), "w2_abs": ("w2_i64",), "w2_sum": ("w2_abs",), "w2_scaled": ("w2_sum",),
    "layer2_bound": ("b2_abs", "w2_scaled"), "layer1_greater": ("layer1_bound",), "layer1_over": ("layer1_greater",),
    "layer2_greater": ("layer2_bound",), "layer2_over": ("layer2_greater",), "product_mul": ("layer1_bound",),
    "product_add": ("product_mul",), "product_greater": ("product_add",), "product_over": ("product_greater",),
}
_INT_CONSTANTS = {"codes_minus128": (-128,), "nonpositive": (0,), "range_low": (0,), "range_high": (1,),
                  "weights_low": (-127,), "weights_high": (127,), "weights_scaled": (127,),
                  "bounds_greater": (2147483647,), "w1_scaled": (127,), "w2_scaled": (127,),
                  "layer1_greater": (2147483647,), "layer2_greater": (2147483647,), "product_add": (536870912,)}
_SITE_SOURCES = {
    ("affine_model_validation", "weights_minus128"): ("weights",),
    ("affine_model_validation", "weights_any"): ("weights_minus128",),
    ("affine_model_validation", "weights_i64"): ("weights",),
    ("affine_model_validation", "weights_abs"): ("weights_i64",),
    ("affine_model_validation", "weights_sum"): ("weights_abs",),
    ("affine_model_validation", "weights_scaled"): ("weights_sum",),
    ("gate_model_validation", "weights_minus128"): ("weights_i8",),
    ("gate_model_validation", "weights_any"): ("weights_minus128",),
    ("gate_model_validation", "weights_abs"): ("bound_weights_i64",),
    ("gate_model_validation", "weights_sum"): ("weights_abs",),
    ("receiver_probability_validation", "finite"): ("probabilities",),
}
_INT_CONSTANTS.update(weights_minus128=(-128,), w1_minus128=(-128,), w2_minus128=(-128,), product_greater=((1 << 63) - 1,))


def _fail(message):
    raise ValueError("validation dataflow: " + message)


def _strict(left, right):
    if type(left) is not type(right): return False
    if isinstance(right, dict): return set(left) == set(right) and all(_strict(left[key], right[key]) for key in right)
    if isinstance(right, list): return len(left) == len(right) and all(_strict(a, b) for a, b in zip(left, right))
    return left == right


def _array(snapshot):
    return isinstance(snapshot, Mapping) and snapshot.get("kind") in _ARRAY_KINDS


def _snapshot(snapshot, *, root=False, depth=0):
    if not isinstance(snapshot, Mapping) or type(snapshot.get("kind")) is not str:
        _fail("snapshot schema")
    if _array(snapshot):
        required = {"kind", "dtype", "shape", "hex", "sha256", "bytes", "storage_token"}
        if snapshot.get("kind") == "opaque_array":
            required = {"kind", "dtype", "shape", "bytes", "reason", "storage_token"}
        if set(snapshot) != required or type(snapshot["storage_token"]) is not int or snapshot["storage_token"] < 0:
            _fail("array snapshot")
    elif snapshot.get("kind") == "python_scalar":
        if set(snapshot) != {"kind", "type", "value"} or snapshot["type"] not in {"bool", "int", "float", "str", "NoneType"}:
            _fail("scalar snapshot")
    elif snapshot.get("kind") == "numpy_scalar":
        if set(snapshot) != {"kind", "dtype", "hex"}: _fail("numpy scalar snapshot")
    elif root and snapshot.get("kind") == "python_sequence":
        if depth > 16 or set(snapshot) != {"kind", "type", "values"} or snapshot["type"] not in {"list", "tuple"} or type(snapshot["values"]) is not list or len(snapshot["values"]) > 4096:
            _fail("sequence root")
        for value in snapshot["values"]: _snapshot(value, root=True, depth=depth+1)
    else:
        _fail("opaque/sequence operands are not accepted dataflow roots")


def _integer(snapshot, value):
    return snapshot == {"kind": "python_scalar", "type": "int", "value": value}


def _i64_scalar(snapshot, value=None):
    if not isinstance(snapshot, Mapping) or snapshot.get("kind") != "numpy_scalar" or snapshot.get("dtype") not in {"<i8", "=i8"}:
        return False
    return value is None or snapshot.get("hex") == int(value).to_bytes(8, "little", signed=True).hex()


def _guard(name, result):
    """Accepted validator branches must not carry a rejected guard outcome."""
    if name.endswith(("_any", "_over")):
        if result != {"kind": "numpy_scalar", "dtype": "|b1", "hex": "00"}:
            _fail("accepted rejection guard")
    if name.endswith("_all"):
        if result != {"kind": "numpy_scalar", "dtype": "|b1", "hex": "01"}:
            _fail("accepted positive guard")


def validate_accepted_validation_dataflow(record):
    """Validate dataflow of exactly the nine accepted finite site recipes.

    This consumes an observer record only; it does not replay NumPy arithmetic,
    manufacture root provenance, or make a deployment-cost claim.
    """
    if not isinstance(record, Mapping) or record.get("schema") != _SCHEMA or type(record.get("calls")) is not list:
        _fail("record schema")
    counts = {site: 0 for site in _SITES}; events_checked = roots = links = guards = 0
    for ordinal, call in enumerate(record["calls"]):
        if (not isinstance(call, Mapping) or call.get("ordinal") != ordinal or type(call.get("site")) is not str
                or call["site"] not in _SITES or call.get("outcome") != "returned" or call.get("error") is not None):
            _fail("accepted call")
        site, events = call["site"], call.get("events")
        if not isinstance(events, list) or len(events) != len(_TEMPLATES[site]): _fail("site recipe")
        named_results = {}; token_snapshots = {}
        for index, event in enumerate(events):
            if (not isinstance(event, Mapping) or event.get("ordinal") != index or event.get("op") != _TEMPLATES[site][index]
                    or event.get("name") != _NAMES[site][index] or type(event.get("operands")) is not list
                    or not isinstance(event.get("result"), Mapping) or type(event.get("result_aliases_operand")) is not bool):
                _fail("event recipe")
            operands, result = event["operands"], event["result"]
            kwargs = {}
            if event['op'] == 'astype': kwargs = {'dtype': '|i1' if event['name'] == 'weights_i8' else '<i8'}
            if site == 'gate_model_validation' and event['name'] == 'weights_i64': kwargs['copy'] = False
            elif event['op'] == 'sum' and site != 'gate_model_validation': kwargs = {'axis': 0}
            elif event['op'] == 'asarray' and site in {'receiver_scale_validation','receiver_probability_validation'}: kwargs = {'dtype': '<f8'}
            if not _strict(event.get('kwargs'), kwargs): _fail('source operation kwargs differ')
            for operand in operands: _snapshot(operand, root=event["op"] == "asarray")
            _snapshot(result)
            for snapshot in operands + [result]:
                if _array(snapshot):
                    token = snapshot["storage_token"]
                    known = token_snapshots.get(token)
                    if known is not None and not _strict(known, snapshot):
                        _fail("storage token has mutable contents")
                    token_snapshots[token] = snapshot
            if event["op"] == "asarray":
                if len(operands) != 1: _fail("root arity")
                roots += int(_array(operands[0]))
            else:
                if event["op"] not in _INTRINSIC_OPS: _fail("operation")
                sources = _SITE_SOURCES.get((site, event["name"]), _SOURCES.get(event["name"]))
                if sources is None: _fail("missing source recipe")
                arrays = [operand for operand in operands if _array(operand)]
                if len(arrays) != len(sources): _fail("array source arity")
                for operand, source_name in zip(arrays, sources):
                    if source_name not in named_results or not _strict(operand, named_results[source_name]):
                        _fail("disconnected or mutated named operand")
                    links += 1
                constants = _INT_CONSTANTS.get(event["name"], ())
                scalar = [operand for operand in operands if not _array(operand)]
                constant_descriptors = [{"kind": "python_scalar", "type": "int", "value": value} for value in constants]
                if not _strict(scalar, constant_descriptors) and event['name'] != 'product_mul':
                    _fail("intrinsic scalar differs")
                if event["name"] == "product_mul" and len(scalar) != 1:
                    _fail("int64 scalar arity")
                if event["name"] == "product_mul" and not _i64_scalar(scalar[0]): _fail("multiplier scalar type")
                wanted = [named_results[name] for name in sources]
                if event['name'] in {'weights_scaled','w1_scaled','w2_scaled'}: wanted = constant_descriptors + wanted
                else: wanted += scalar
                if not _strict(operands, wanted): _fail('source operand order differs')
            if _array(result) and event["result_aliases_operand"]:
                if not any(_strict(result, operand) for operand in operands if _array(operand)):
                    _fail("alias result identity")
            _guard(event["name"], result)
            if event["name"].endswith(("_any", "_all", "_over")):
                guards += 1
            named_results[event["name"]] = result; events_checked += 1
        counts[site] += 1
    return {"accepted_calls": sum(counts.values()), "site_counts": counts,
            "events_checked": events_checked, "root_array_operands": roots,
            "intermediate_array_links": links, "accepted_guards": guards,
            "conventions": dict(_CONVENTIONS), "complete_deployment_cost": False}


__all__ = ["validate_accepted_validation_dataflow"]
