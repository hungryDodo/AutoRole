import pytest
import numpy as np
from hashlib import sha256

from autorole.models.gas_cost_partition import _bindings, _evidence_selector


def test_source_binding_hashes_bytes_without_filesystem_access():
    result = _bindings({"src/example.py": b"payload"})
    assert result["src/example.py"]["bytes"] == 7
    assert len(result["src/example.py"]["sha256"]) == 64


def test_source_binding_rejects_tampered_digest():
    with pytest.raises(ValueError, match="digest mismatch"):
        _bindings({"src/example.py": {"content": b"payload", "sha256": "0" * 64}})


def test_source_binding_rejects_absolute_or_parent_paths():
    with pytest.raises(ValueError):
        _bindings({"../src/example.py": b"payload"})
    with pytest.raises(ValueError):
        _bindings({"/tmp/example.py": b"payload"})


def test_typed_memoryview_content_counts_bytes_equally_to_direct_form():
    content=memoryview(np.arange(6,dtype='<u4').reshape(2,3))
    direct=_bindings({'src/example.py':content})
    wrapped=_bindings({'src/example.py':{'content':content,'sha256':sha256(bytes(content)).hexdigest()}})
    assert direct==wrapped and direct['src/example.py']['bytes']==24


def test_nested_selector_presence_does_not_substitute_irrelevant_records():
    report={'raw_rollout_counters':{},'finite_payload_execution':{'clocks':'present'}}
    assert _evidence_selector(report,{'id':'raw_input'})[0]['present']is False
    assert _evidence_selector(report,{'id':'host_validation'})==[]
    assert _evidence_selector(report,{'id':'receiver_init'})[0]['present']is False
    report['ownership_execution']={'receiver':{}}
    assert _evidence_selector(report,{'id':'receiver_init'})[0]['present']is True
