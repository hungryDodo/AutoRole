"""Finite owner/lifetime replay for successful byte-row timeline fragments.

This is a row-owner check only.  It neither admits a source nor replaces the
legacy timeline, byte-stream, parser, or complete-cost validators.
"""
from __future__ import annotations

import re
from collections.abc import Mapping


_SCHEMA = "autorole.gas-joined-payload-timeline.v1"
_FIELDS = re.compile(rb"[^\x09-\x0d\x1c-\x20]+")
_CONVENTION = {
    "scope": "successful width-92 selected-field byte-row owners and actual weak releases",
    "source": "caller-supplied already-consumed rows; no archive/native admission",
    "physical_memory_claim": False,
    "complete_deployment_cost": False,
}


def _fail(message):
    raise ValueError("joined row owners: " + message)


def _selection(frontend):
    if not isinstance(frontend, Mapping) or frontend.get("expected_width") != 92:
        _fail("frontend width differs")
    nodes = frontend.get("selected_nodes")
    if (not isinstance(nodes, list) or not nodes or any(type(node) is not int or not 0 <= node < 9 for node in nodes)
            or len(nodes) != len(set(nodes))): _fail("frontend selected nodes differ")
    return tuple(nodes)


def _source_rows(original_rows, nodes):
    try: iterator = iter(original_rows)
    except TypeError as exc: raise ValueError("joined row owners: original_rows must be iterable") from exc
    rows = []
    for item in iterator:
        if not isinstance(item, tuple) or len(item) != 2: _fail("source row tuple differs")
        second, line = item
        if type(second) is not int or not 0 <= second < 80 or type(line) is not bytes or not 1 <= len(line) <= 8192:
            _fail("source row type/bounds differ")
        fields = list(_FIELDS.finditer(line))
        if len(fields) != 92: _fail("source row width differs")
        lengths = []
        for node in nodes:
            for channel in range(8):
                match = fields[12 + 9 * node + channel]
                lengths.append(match.end() - match.start())
        rows.append((second, len(line), tuple(lengths)))
    return rows


def _allocate(token, role, size, domain):
    return {"op": "allocate", "token": token, "role": role, "bytes": size, "domain": domain}


def _release(token, kind):
    return {"op": "release", "token": token, "kind": kind}

def _same(left, right):
    if type(left) is not type(right): return False
    if isinstance(right, dict): return set(left) == set(right) and all(_same(left[k], right[k]) for k in right)
    if isinstance(right, list): return len(left) == len(right) and all(_same(a,b) for a,b in zip(left,right))
    return left == right


def _expected(row_length, token_lengths):
    events = [_allocate("r0", "source_row", row_length, "source_adapter"),
              _allocate("r1", "field_spans", 368, "source_adapter"),
              _allocate("r2", "adapter_output", 8 * len(token_lengths), "deployment")]
    token = 3
    for length in token_lengths:
        selected, digits, result = f"r{token}", f"r{token + 1}", f"r{token + 2}"; token += 3
        events.extend((_allocate(selected, "selected_token", length, "deployment"),
                       _allocate(digits, "parser_digits", 1024, "deployment"),
                       _allocate(result, "parser_result", 8, "deployment"),
                       _release(result, "weak_array_release"),
                       _release(digits, "weak_array_release"),
                       _release(selected, "production_last_use")))
    events.extend((_release("r1", "weak_array_release"),
                   _release("r2", "weak_array_release"),
                   _release("r0", "source_production_last_use")))
    return events


def _template(template, row_length, token_lengths):
    if not isinstance(template, Mapping) or set(template) != {"before", "events"}:
        _fail("row template schema differs")
    if not isinstance(template["before"], dict) or not isinstance(template["events"], list): _fail("row template differs")
    # Baseline owners may exist outside a row; the row fragment itself must
    # never consume or release one of them.
    for event in template["events"]:
        if not isinstance(event, Mapping): _fail("row event differs")
        if "token" in event and not (isinstance(event["token"], str) and event["token"].startswith("r")):
            _fail("cross-row owner use")
    expected = _expected(row_length, token_lengths)
    if not _same(template["events"], expected): _fail("row owner/lifetime recipe differs")


def validate_joined_row_owners(timeline, frontend, *, original_rows):
    """Bind normalized successful-row templates to exact external row lengths.

    ``original_rows`` is evidence supplied by the caller as ``(second, bytes)``
    pairs.  Only byte lengths and selected token lengths are checked here;
    source identity/value validation remains in the byte-stream verifier.
    """
    nodes = _selection(frontend)
    if not isinstance(timeline, Mapping) or timeline.get("schema") != _SCHEMA:
        _fail("timeline schema differs")
    templates, runs = timeline.get("row_templates"), timeline.get("row_runs")
    if not isinstance(templates, dict) or not isinstance(runs, list): _fail("timeline rows differ")
    rows = _source_rows(original_rows, nodes)
    at = 0; used = set(); template_checks = 0; parsed = set()
    for run in runs:
        if (not isinstance(run, Mapping) or set(run) != {"second", "first_sample", "count", "template"}
                or type(run["second"]) is not int or type(run["first_sample"]) is not int or type(run["count"]) is not int
                or run["count"] < 1 or type(run["template"]) is not str): _fail("row run differs")
        if run["template"] not in templates or run["first_sample"] < 0 or at + run["count"] > len(rows): _fail("row run bounds differ")
        for offset in range(run["count"]):
            second, row_length, token_lengths = rows[at + offset]
            if second != run["second"]: _fail("row run source clock differs")
            key = (run["template"], row_length, token_lengths)
            if key not in parsed:
                _template(templates[run["template"]], row_length, token_lengths)
                parsed.add(key)
            used.add(run["template"]); template_checks += 1
        at += run["count"]
    if at != len(rows) or set(templates) != used: _fail("missing or extra row template")
    return {"row_count": at, "selected_nodes": list(nodes), "templates_checked": len(used),
            "row_template_checks": template_checks, "convention": dict(_CONVENTION),
            "complete_deployment_cost": False, "native_member_admission": False}


__all__ = ["validate_joined_row_owners"]
