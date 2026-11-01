"""Prospective deployment-cost domain checks, separate from cost evidence.

The domain document is an inventory of what would have to be measured.  It is
deliberately not a mechanism for upgrading an incomplete logical cost report.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from .gas_costs import AXES, validate_cost_report


SCHEMA = "autorole.gas-deployment-cost-domain.v1"
PROSPECTIVE_STATUS = "PROSPECTIVE_DOMAIN_SPEC_NOT_EVIDENCE_CLOSURE"
COMPONENT_IDS = frozenset((
    "raw_input", "raw_parser", "frontend_init", "frontend_runtime",
    "wrapper_transfer", "kernel_init", "kernel_runtime", "gate_init",
    "gate_runtime", "belief_init", "belief_runtime", "local_policy_init",
    "caller_context_cache", "wire_codec", "caller_packets", "receiver_init",
    "receiver_runtime", "caller_predictions", "runtime_configuration",
    "host_validation", "provenance_source_adapter", "offline_evaluator",
))
DOMAIN_KEYS = frozenset(("deployment", "source_adapter", "training", "evaluation", "audit_runtime"))
_ROOT_KEYS = frozenset(("schema", "status", "scientific_protocol", "scientific_commit", "axes",
                        "input_contract", "domains", "components", "closure_rules", "exclusions"))
_COMPONENT_KEYS = frozenset(("id", "domain", "owner", "source", "symbol", "multiplicity", "axes", "required_evidence"))


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _nonempty_shape(value, name):
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a nonempty structured value")
    if isinstance(value, str):
        return _text(value, name)
    if isinstance(value, Mapping):
        if not value:
            raise ValueError(f"{name} must not be empty")
        for key, child in value.items():
            _text(key, f"{name} key")
            _nonempty_shape(child, f"{name}.{key}")
        return value
    if isinstance(value, list):
        if not value:
            raise ValueError(f"{name} must not be empty")
        for child in value:
            _nonempty_shape(child, name)
        return value
    raise ValueError(f"{name} must be text, mapping, or list")


def validate_cost_domain(domain):
    """Validate and deep-copy a finite, prospective cost-domain document."""
    value = deepcopy(dict(_mapping(domain, "cost domain")))
    if set(value) != _ROOT_KEYS:
        raise ValueError("cost domain has missing or unknown root keys")
    if value["schema"] != SCHEMA or value["status"] != PROSPECTIVE_STATUS:
        raise ValueError("cost domain cannot claim evidence closure")
    for key in ("scientific_protocol", "scientific_commit"):
        _text(value[key], key)
    if not isinstance(value["axes"], list) or tuple(value["axes"]) != AXES:
        raise ValueError("cost domain axes must be the exact ordered logical cost axes")
    _nonempty_shape(_mapping(value["input_contract"], "input_contract"), "input_contract")
    domains = _mapping(value["domains"], "domains")
    if set(domains) != DOMAIN_KEYS:
        raise ValueError("cost domain domains must be the finite declared domains")
    for name, description in domains.items():
        _nonempty_shape(description, f"domains.{name}")
    components = value["components"]
    if not isinstance(components, list) or len(components) != len(COMPONENT_IDS):
        raise ValueError("components must contain each finite component exactly once")
    identifiers = []
    for index, component in enumerate(components):
        component = _mapping(component, f"components[{index}]")
        if set(component) != _COMPONENT_KEYS:
            raise ValueError("component has missing or unknown fields")
        identifier = _text(component["id"], "component id")
        identifiers.append(identifier)
        if component["domain"] not in DOMAIN_KEYS:
            raise ValueError("component domain is unknown")
        for key in ("owner", "multiplicity", "required_evidence"):
            _nonempty_shape(component[key], f"component {identifier} {key}")
        source = _text(component["source"], "component source")
        source_path = Path(source)
        if source_path.is_absolute() or ".." in source_path.parts or not source_path.parts:
            raise ValueError("component source must be a repository-relative path")
        _text(component["symbol"], "component symbol")
        component_axes = component["axes"]
        if (not isinstance(component_axes, list) or not component_axes
                or any(not isinstance(axis, str) or axis not in AXES for axis in component_axes)
                or len(set(component_axes)) != len(component_axes)):
            raise ValueError("component axes must be a nonempty unique subset of domain axes")
    if set(identifiers) != COMPONENT_IDS or len(set(identifiers)) != len(identifiers):
        raise ValueError("component identifiers must be complete and unique")
    for key in ("closure_rules", "exclusions"):
        if not isinstance(value[key], list) or not value[key]:
            raise ValueError(f"{key} must be a list")
        for item in value[key]:
            _nonempty_shape(item, key)
    return value


def _qualified_nodes(tree):
    found = {}
    def walk(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}.{node.name}" if prefix else node.name
                found[name] = node
                if isinstance(node, ast.ClassDef):
                    walk(node.body, name)
    walk(tree.body)
    return found


def _symbol_node(nodes, symbol, path):
    """Resolve only the declared qualified name, never a convenient suffix."""
    expected = set(nodes)
    expected.update(f"{path.stem}.{name}" for name in nodes)
    if symbol not in expected:
        return None
    name = symbol[len(path.stem) + 1:] if symbol.startswith(f"{path.stem}.") else symbol
    return nodes[name]


def _buffer_assignment_audit(path):
    """Conservative AST audit of assignments that could close buffer gaps."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    node = _qualified_nodes(tree).get("_derive_v5")
    if node is None:
        return {"auditable": False, "completion_path_implemented": False,
                "unknown_patterns": ["_derive_v5 not found"], "assignments": [],
                "initial_direct_nonempty_assignments": {}, "nonempty_reassignments": [],
                "monotone_extensions": []}
    targets = {"buffer_reads_writes_bytes", "peak_live_buffers"}
    assignments, monotone_extensions, unknown = [], [], []
    for child in ast.walk(node):
        if isinstance(child, ast.Assign):
            target_nodes, assigned = child.targets, child.value
        elif isinstance(child, ast.AnnAssign):
            target_nodes, assigned = [child.target], child.value
        else:
            continue
        for target in target_nodes:
            if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                    and target.value.id == "axes" and isinstance(target.slice, ast.Constant)
                    and target.slice.value in targets):
                unknown.append(f"line {child.lineno}: whole-axis replacement")
                continue
            if (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Slice)
                    and isinstance(target.value, ast.Subscript)
                    and isinstance(target.value.slice, ast.Constant)
                    and target.value.slice.value == "missing_components"):
                unknown.append(f"line {child.lineno}: missing_components slice replacement")
                continue
            # Inventory this direct form and the recognized destructive forms
            # above; arbitrary aliases and programs are outside this audit.
            if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Subscript)):
                continue
            def literal(subscript):
                return subscript.value if isinstance(subscript, ast.Constant) and isinstance(subscript.value, str) else None
            axis, field = literal(target.value.slice), literal(target.slice)
            if (field == "missing_components" and axis is None
                    and isinstance(target.value.value, ast.Name) and target.value.value.id == "axes"):
                unknown.append(f"line {child.lineno}: dynamic-axis missing_components assignment")
                continue
            if axis not in targets or field != "missing_components":
                continue
            if isinstance(assigned, ast.List) and assigned.elts and all(isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value for x in assigned.elts):
                assignments.append({"axis": axis, "line": child.lineno, "values": [x.value for x in assigned.elts]})
            else:
                unknown.append(f"line {child.lineno}: nonliteral or empty missing_components assignment")
    # Append/extend cannot remove an existing gap; record those operations rather
    # than treating them as a universal program proof.  Removal remains unknown.
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr in {"clear", "pop", "remove", "append", "extend"}:
            rendered = ast.unparse(child.func.value)
            if "missing_components" in rendered:
                if child.func.attr in {"append", "extend"}:
                    monotone_extensions.append({"line": child.lineno, "operation": child.func.attr})
                else:
                    unknown.append(f"line {child.lineno}: removing missing_components call")
    initial = {axis: next((entry for entry in assignments if entry["axis"] == axis), None) for axis in targets}
    reassignments = [entry for entry in assignments if entry is not initial[entry["axis"]]]
    return {"auditable": all(initial.values()) and not unknown,
            "completion_path_implemented": False,
            "scope": "recognized assignment/mutation inventory of pinned current source, not a general program completion proof",
            "assignments": assignments, "initial_direct_nonempty_assignments": initial,
            "nonempty_reassignments": reassignments,
            "monotone_extensions": monotone_extensions, "unknown_patterns": unknown}


def audit_cost_domain_source(domain, root: Path):
    """Anchor declared sources and conservatively inspect current buffer gaps."""
    domain = validate_cost_domain(domain)
    root = Path(root)
    anchors, unavailable = [], []
    for component in domain["components"]:
        path = root / component["source"]
        if not path.is_file():
            unavailable.append(component["id"])
            continue
        try:
            source = path.read_text(encoding="utf-8")
            nodes = _qualified_nodes(ast.parse(source, filename=str(path)))
        except (OSError, UnicodeDecodeError, SyntaxError):
            unavailable.append(component["id"])
            continue
        node = _symbol_node(nodes, component["symbol"], path)
        if node is None:
            unavailable.append(component["id"])
            continue
        anchors.append({"component_id": component["id"], "source": component["source"],
                        "symbol": component["symbol"], "sha256": sha256(source.encode()).hexdigest(),
                        "lineno": node.lineno, "end_lineno": node.end_lineno})
    v5_path = root / "src/autorole/models/gas_costs_v5.py"
    buffer_audit = _buffer_assignment_audit(v5_path) if v5_path.is_file() else {
        "auditable": False, "completion_path_implemented": False,
        "assignments": [], "initial_direct_nonempty_assignments": {},
        "nonempty_reassignments": [], "monotone_extensions": [],
        "unknown_patterns": ["gas_costs_v5.py unavailable"]}
    if v5_path.is_file():
        buffer_audit.update(source=str(v5_path.relative_to(root)), source_sha256=sha256(v5_path.read_bytes()).hexdigest())
    return {"source_catalogue_available": not unavailable and len(anchors) == len(domain["components"]),
            "missing_components": unavailable, "source_anchors": anchors,
            # The current source contains only incomplete-list assignments.  A
            # future evidence-driven handler must be audited explicitly; a YAML
            # definition is never such a handler.
            "observed_deployment_completion_handler": False,
            "buffer_gap_audit": buffer_audit}


def assess_cost_readiness(domain, cost_reports: list[dict], source_audit: dict, archive_evidence: dict):
    """Report readiness without allowing a prospective definition to close evidence."""
    domain = validate_cost_domain(domain)
    if not isinstance(cost_reports, list) or not isinstance(source_audit, Mapping) or not isinstance(archive_evidence, Mapping):
        raise ValueError("reports, source audit, and archive evidence have invalid shapes")
    validated = []
    for report in cost_reports:
        validated.append(validate_cost_report(report))
    complete = bool(validated) and all(
        isinstance(report.get("axes"), Mapping) and set(report["axes"]) == set(AXES)
        and all(axis.get("complete") is True and not axis.get("missing_components") for axis in report["axes"].values())
        for report in validated)
    buffer = source_audit.get("buffer_gap_audit")
    completion = (isinstance(buffer, Mapping) and buffer.get("completion_path_implemented") is True
                  and source_audit.get("observed_deployment_completion_handler") is True)
    catalogue = source_audit.get("source_catalogue_available") is True
    # `complete: true` is not an archive authority.  The caller may pass only
    # terminal-result metadata after it has independently verified that result.
    archive_complete = (archive_evidence.get("terminal_result_verified") is True
                        and archive_evidence.get("transfer_complete") is True
                        and archive_evidence.get("complete_catalogue") is True)
    blockers = []
    if not catalogue: blockers.append("validated source catalogue is unavailable")
    if not validated: blockers.append("no actual validated cost reports")
    if not complete: blockers.append("actual reports do not complete all 17 cost axes")
    if not completion: blockers.append("buffer completion path is not implemented")
    if not archive_complete: blockers.append("verified archive terminal result lacks a complete catalogue")
    ready = not blockers
    return {"reports_validated": len(validated), "count": len(validated),
            "all17cost_axes_complete": complete, "buffer_completion_path_implemented": completion,
            "source_catalogue_available": catalogue, "archive_complete_catalogue": archive_complete,
            "observed_deployment_completion_handler": source_audit.get("observed_deployment_completion_handler") is True,
            "scientific_pilot_ready": ready, "publication_ready": False, "blockers": blockers,
            "scope": "prospective finite deployment-cost inventory; not native quality, timing, energy, or RAM evidence",
            "domain_status": domain["status"]}

