"""Evidence partition for the prospective gas deployment-cost domain.

This module only partitions already validated v5 evidence.  It deliberately
does not add cost, infer completeness, or turn prospective obligations into
deployment claims.
"""
from __future__ import annotations

from collections.abc import Mapping
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import PurePosixPath

from .gas_cost_domain import validate_cost_domain, _qualified_nodes, _symbol_node
from .gas_costs import AXES, validate_cost_report

def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _bindings(value):
    if not isinstance(value, Mapping):
        raise ValueError("source_bindings must be a mapping")
    result = {}
    for path, raw in value.items():
        if not isinstance(path, str) or not path or path.startswith("/") or ".." in path.split("/"):
            raise ValueError("source binding path must be repository-relative")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            payload = bytes(raw)
            result[path] = {"sha256": sha256(payload).hexdigest(), "bytes": len(payload)}
        elif isinstance(raw, Mapping):
            digest = raw.get("sha256")
            content = raw.get("content")
            if isinstance(content, (bytes, bytearray, memoryview)):
                payload = bytes(content)
                computed = sha256(payload).hexdigest()
                if not isinstance(digest, str) or len(digest) != 64 or digest.lower() != computed:
                    raise ValueError("source binding digest mismatch")
                result[path] = {"sha256": computed, "bytes": len(payload)}
            else:
                raise ValueError("source binding requires exact content bytes")
        else:
            raise ValueError("invalid source binding")
    return result


def _source_record(domain, bindings):
    bound = _bindings(bindings)
    expected = {component["source"] for component in domain["components"]}
    if set(bound) != expected:
        raise ValueError("source bindings must exactly match unique domain sources")
    rows = []
    for component in domain["components"]:
        path = component["source"]
        if path not in bound:
            raise ValueError(f"missing source binding: {path}")
        raw = bindings[path]
        payload = bytes(raw['content'] if isinstance(raw, Mapping) else raw)
        try:
            nodes = _qualified_nodes(ast.parse(payload.decode('utf-8'), filename=path))
        except (SyntaxError, UnicodeDecodeError) as error:
            raise ValueError('source binding must be valid Python') from error
        symbol = _symbol_node(nodes, component['symbol'], PurePosixPath(path))
        if symbol is None:
            raise ValueError('source component symbol missing')
        rows.append({"component_id": component['id'], "path": path, **bound[path],
                     'symbol': component['symbol'], 'lineno': symbol.lineno, 'end_lineno': symbol.end_lineno})
    return rows


def _evidence_selector(report, component):
    """Name only actual report fields; missing selectors remain obligations."""
    selectors = {
        "raw_input": ["raw_rollout_counters.frontend_record"],
        "raw_parser": ["raw_payload_execution", "raw_payload_summary"],
        "frontend_init": ["ownership_execution.frontends"], "frontend_runtime": ["raw_rollout_counters.frontend_record"],
        "wrapper_transfer": ["raw_rollout_counters.frontend_record"], "kernel_init": ["execution_buffers.kernel"],
        "kernel_runtime": ["execution_buffers.kernel"], "gate_init": ["ownership_execution.gate"],
        "gate_runtime": ["execution_buffers.gate"], "belief_init": ["ownership_execution.beliefs"],
        "belief_runtime": ["execution_buffers.wire"], "local_policy_init": ["ownership_execution.local_policy"],
        "caller_context_cache": ["ownership_execution.caller"], "wire_codec": ["execution_buffers.wire"],
        "caller_packets": ["ownership_execution.caller"], "receiver_init": ["ownership_execution.receiver"],
        "receiver_runtime": ["execution_buffers.receiver"], "caller_predictions": ["ownership_execution.caller"],
        "runtime_configuration": ["supplementary_policy_work"], "host_validation": [],
        "provenance_source_adapter": [], "offline_evaluator": ["evaluation_work"],
    }
    def present(selector):
        value = report
        for key in selector.split('.'):
            if not isinstance(value, dict) or key not in value:
                return False
            value = value[key]
        return True
    return [{"selector": s, "present": present(s), 'scope': 'related evidence; obligations remain unresolved'}
            for s in selectors[component["id"]]]


def _numeric_reconciliation(report):
    raw = report["raw_payload_summary"]
    finite = report["finite_payload_summary"]
    axes = report["axes"]
    required = ("surfaced_parser_traffic_bytes", "normalization_read_bytes",
                "normalization_write_bytes", "additional_raw_traffic_bytes", "parsed_channel_values")
    if any(k not in raw for k in required):
        raise ValueError("raw payload summary lacks conservation fields")
    if any(k not in finite for k in ("actual_clock_RW_bytes", "previous_abstract_clock_RW_bytes",
                                     "clock_RW_adjustment_bytes", "L1_additional_RW_bytes",
                                     "additional_payload_RW_bytes", "additional_persistent_capacity_bytes")):
        raise ValueError("finite payload summary lacks reconciliation fields")
    if raw["surfaced_parser_traffic_bytes"] + raw["normalization_read_bytes"] + raw["normalization_write_bytes"] != raw["additional_raw_traffic_bytes"]:
        raise ValueError("raw payload traffic is not conserved")
    if finite["actual_clock_RW_bytes"] - finite["previous_abstract_clock_RW_bytes"] != finite["clock_RW_adjustment_bytes"]:
        raise ValueError("clock adjustment is not conserved")
    if finite["additional_payload_RW_bytes"] != finite["clock_RW_adjustment_bytes"] + finite["L1_additional_RW_bytes"]:
        raise ValueError("finite payload traffic is not conserved")
    return {
        "raw_surface_and_audit_traffic": {"value": raw["additional_raw_traffic_bytes"], "unit": "bytes", "comparator": "exact_equal",
                                "parts": {k: raw[k] for k in required[:3]},
                                "domains": {'surfaced_parser_traffic_bytes': 'legacy_deployment_reference',
                                            'normalization_read_bytes': 'audit_runtime',
                                            'normalization_write_bytes': 'audit_runtime'}},
        "parsed_channel_values": {"value": raw["parsed_channel_values"], "unit": "values", "comparator": "exact_equal"},
        "clock_RW": {"actual": finite["actual_clock_RW_bytes"], "previous": finite["previous_abstract_clock_RW_bytes"],
                      "adjustment": finite["clock_RW_adjustment_bytes"], "unit": "bytes", "comparator": "exact_equal"},
        "L1_additional_RW": {"value": finite["L1_additional_RW_bytes"], "unit": "bytes", "comparator": "exact_equal"},
        "finite_additional_RW": {"value": finite["additional_payload_RW_bytes"], "unit": "bytes", "comparator": "exact_equal"},
        "capacity_delta": {"value": finite["additional_persistent_capacity_bytes"], "unit": "bytes", "comparator": "exact_equal"},
        "legacy_buffer_axis": {"value": axes["buffer_reads_writes_bytes"]["value"], "unit": "bytes", "comparator": "unchanged_reference"},
    }


def derive_cost_partition(report, domain_spec, source_bindings):
    validated = validate_cost_report(report)
    domain = validate_cost_domain(domain_spec)
    if "raw_payload_summary" not in validated or "finite_payload_summary" not in validated:
        raise ValueError("partition requires actual v5 raw and finite payload summaries")
    sources = _source_record(domain, source_bindings)
    components = []
    for component in domain["components"]:
        # Source-admission and offline evaluation are distinct domains; their
        # records never silently become paid deployment cost.
        disposition = "separate_domain" if component["domain"] in {"source_adapter", "evaluation", "audit_runtime"} else "unresolved"
        components.append({
            "id": component["id"], "disposition": disposition, 'domain': component['domain'],
            "source": component["source"], "symbol": component["symbol"],
            "owner": deepcopy(component["owner"]), "multiplicity": deepcopy(component["multiplicity"]),
            "axes": list(component["axes"]), "obligations": deepcopy(component["required_evidence"]),
            "source_evidence_selectors": _evidence_selector(validated, component),
        })
    return {
        "schema": "autorole.gas-cost-partition.v1",
        "status": "PARTITIONED_VALIDATED_REPORT_INCOMPLETE",
        "report_sha256": _digest(validated),
        "domain_sha256": _digest(domain),
        "source_bindings": sources,
        'source_binding_scope': 'supplied current Python snapshots and symbol anchors; original execution provenance is retained in parent artifacts',
        "axes": list(AXES), "component_count": len(components),
        "mapping_complete": True, "cost_complete": False,
        "native_archive_prerequisite": "unresolved_and_separate_from_algorithm_cost",
        "legacy_axis_vector": deepcopy(validated['axes']),
        "legacy_derived": deepcopy(validated['derived']),
        "legacy_coverage": deepcopy(validated['coverage']),
        "components": components,
        "raw_payload_summary": deepcopy(validated["raw_payload_summary"]),
        "finite_payload_summary": deepcopy(validated["finite_payload_summary"]),
        "raw_payload_reconciliation": _numeric_reconciliation(validated),
        "notes": ["v5 totals and labels are retained; open obligations are not upgraded"],
        'replacement': {'applied': False, 'parser741_compatibility_counters': 'reference_only; never actual Decimal or division work',
                        'clock740_bookkeeping': 'all observed reads retained; deployment versus bookkeeping split unresolved',
                        'peak_policy': 'retained reference axis; independent peaks are never summed or maximized into closure',
                        'backend_units': 'versioned digitwise steps and independent compiled actor differences remain separate; no incompatible scalar sum'},
    }


def validate_cost_partition(record, report, domain_spec, source_bindings):
    if not isinstance(record, Mapping):
        raise ValueError("cost partition must be a mapping")
    expected = derive_cost_partition(report, domain_spec, source_bindings)
    if not _strict_equal(record, expected):
        raise ValueError("cost partition does not match validated report, domain, or source bindings")
    return deepcopy(expected)


def _strict_equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(right, dict):
        return set(left) == set(right) and all(_strict_equal(left[k], right[k]) for k in right)
    if isinstance(right, list):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    return left == right


__all__ = ["derive_cost_partition", "validate_cost_partition"]
