import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/data'))
import casas_static_runtime as runtime


def values(ticks=77):
    on = np.zeros((ticks, 31), np.uint16); off = on.copy()
    on[1, 2], off[2, 7], on[3, 2], off[4, 7] = 3, 9, 65535, 65535
    on[31, 2], off[46, 7] = 5, 6
    on[1, 11] = 8
    return on, off


@pytest.mark.parametrize('offset', [43, 86400])
def test_static_pair_every_tick_trace_and_full_oracle(tmp_path, offset):
    on, off = values(); records, layout, compiler = runtime.execute(on, off, (2, 7), offset, tmp_path)
    jobs, proof = runtime.verify(on, off, offset, (2, 7), records)
    assert len(jobs) == 154 and proof['reports'] > 0 and proof['actual_content_checks'] == 0
    assert layout['base_private_payload_bytes'] == 143 and layout['charged_payload_bytes'] == 145
    assert layout['base_private_host_bytes'] == 144 and layout['charged_host_bytes'] == 146 <= 247
    assert compiler['template_sha256'] == runtime.TEMPLATE_SHA256 and (tmp_path/'generated.c').is_file()


def test_counter_tamper_reset_expiry_and_layout(tmp_path):
    on, off = values(); records, _, _ = runtime.execute(on, off, (2, 7), 43, tmp_path)
    tampered = bytearray(records); size = tampered[24]; tampered[25+size] ^= 1
    with pytest.raises(ValueError, match='work counter'):
        runtime.verify(on, off, 43, (2, 7), bytes(tampered))
    _, proof = runtime.verify(on, off, 43, (2, 7), records)
    assert proof['expiries'] > 0 and proof['remaining_records'] >= 0
    reset_records, _, _ = runtime.execute(on, off, (2, 7), 43, tmp_path / 'reset')
    _, reset_proof = runtime.verify(on, off, 43, (2, 7), reset_records)
    assert reset_proof == proof


def test_template_pair_and_uint32_guards(tmp_path):
    template = runtime.TEMPLATE.read_bytes(); source = runtime.generate_source(template, (0, 30))
    assert hashlib.sha256(template).hexdigest() == runtime.TEMPLATE_SHA256 and source.count(b'STATIC_QUERY_NODES') == 3
    with pytest.raises(ValueError): runtime.generate_source(template + b' ', (0, 1))
    with pytest.raises(ValueError): runtime.generate_source(template, (2, 2))
    on, off = np.zeros((2, 31), np.uint16), np.zeros((2, 31), np.uint16)
    with pytest.raises(ValueError): runtime.execute(on, off, (0, 1), 2**32-1, tmp_path/'wrap')
