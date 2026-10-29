"""Known synthetic values, sign/padding/order cases and independent C fixtures."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess

import pytest
from autorole.data.widar_csi import decode_first_record


def fixture(nrx=3, ntx=1, perm=None):
    perm = perm or list(range(1, nrx + 1))
    bits, pairs = [], []
    for k in range(30):
        bits.extend([1, 0, 1])  # skipped bits deliberately nonzero
        for rx in range(nrx):
            for tx in range(ntx):
                values = [((k * 17 + rx * 31 + tx * 47 + v * 127) % 256) - 128 for v in range(2)]
                if not pairs:
                    values = [-128, 127]
                pairs.append(values)
                for value in values:
                    bits.extend(((value & 255) >> j) & 1 for j in range(8))
    padding = (-len(bits)) % 8
    bits.extend([1] * padding)
    payload = bytes(sum(bits[i + j] << j for j in range(8)) for i in range(0, len(bits), 8))
    antenna = sum((slot - 1) << (2 * rx) for rx, slot in enumerate(perm))
    meta = b'\0' * 8 + bytes([nrx, ntx, 200, 201, 202, 129, 35, antenna]) + len(payload).to_bytes(2, 'little') + b'\x01\x01'
    body = meta + payload
    frame = (len(body) + 1).to_bytes(2, 'big') + b'\xbb' + body
    canonical = [None] * len(pairs)
    for k in range(30):
        for rx in range(nrx):
            for tx in range(ntx):
                canonical[k * nrx * ntx + (perm[rx] - 1) * ntx + tx] = pairs[k * nrx * ntx + rx * ntx + tx]
    return frame, dict(shape=[ntx, nrx, 30], perm_one_based=perm, raw_pairs=pairs,
                       canonical_pairs=canonical, padding_bits=padding, record_length_bytes=len(frame))


@pytest.mark.parametrize('nrx', [1, 2, 3])
@pytest.mark.parametrize('ntx', [1, 2, 3])
def test_known_values_all_shapes(nrx, ntx):
    frame, expected = fixture(nrx, ntx)
    assert decode_first_record(frame) == expected
    assert decode_first_record(frame + b'forbidden second frame not parsed') == expected


def test_nonidentity_scatter_and_single_antenna_identity():
    frame, expected = fixture(3, 1, [2, 1, 3])
    result = decode_first_record(frame)
    assert result == expected and result['canonical_pairs'][0] == result['raw_pairs'][1]
    frame, expected = fixture(1, 1)
    changed = bytearray(frame)
    changed[18] = 255  # antenna_sel; MATLAB reader ignores permutation when Nrx=1
    assert decode_first_record(changed) == expected


def test_invalid_permutation_and_wrong_first_record_rejected():
    frame, _ = fixture()
    changed = bytearray(frame)
    changed[18] = 0  # [1,1,1] is not a bijection
    with pytest.raises(ValueError, match='permutation'):
        decode_first_record(changed)
    with pytest.raises(ValueError, match='first record'):
        decode_first_record(b'\0\x01\x01' + frame)
    with pytest.raises(ValueError, match='first record'):
        decode_first_record(frame[:-1])


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    if os.environ.get('WIDAR_CSI_REPLAY_BIN'):
        return Path(os.environ['WIDAR_CSI_REPLAY_BIN']).resolve()
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp('csi_decoder') / 'decode'
    subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror',
                    str(root / 'src/autorole/data/widar_csi_replay.c'), '-o', str(output)], check=True)
    return output


@pytest.mark.parametrize('nrx,ntx,perm', [(1, 1, [1]), (2, 3, [2, 1]), (3, 1, [2, 1, 3]), (3, 3, [3, 1, 2])])
def test_independent_C_matches_known_ground_truth(binary, tmp_path, nrx, ntx, perm):
    frame, expected = fixture(nrx, ntx, perm)
    path = tmp_path / 'synthetic_record.bin'
    path.write_bytes(frame)
    actual = json.loads(subprocess.check_output([str(binary), str(path)], text=True))
    assert actual == expected


def test_C_rejects_extra_record(binary, tmp_path):
    frame, _ = fixture()
    path = tmp_path / 'synthetic_extra.bin'
    path.write_bytes(frame * 2)
    assert subprocess.run([str(binary), str(path)], capture_output=True).returncode != 0
