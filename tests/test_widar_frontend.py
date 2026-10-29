"""CRC, local clocks, causal hold, packet axes and independent DFT controls."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import sys
import zlib

import numpy as np
import pytest

from autorole.data.widar_frontend import (all_windows, cheap_window, heavy_window, inflate_member,
                                          parse_stream, prefix_invariance, round_even_ratio)


def record(t, counter, perm=(1, 2, 3), phase=None, zero=False):
    channels = [[30, 3], [5, 20], [-7, 4]]
    if phase is not None:
        channels[1] = [round(20 * math.cos(phase)), round(20 * math.sin(phase))]
    if zero:
        channels = [[0, 0]] * 3
    payload = bytearray(192)
    bitpos = 0
    for _ in range(30):
        bitpos += 3
        for destination in perm:
            for value in channels[destination - 1]:
                for bit in range(8):
                    payload[(bitpos + bit) // 8] |= (((value & 255) >> bit) & 1) << ((bitpos + bit) % 8)
                bitpos += 8
    code = sum((p - 1) << (2 * i) for i, p in enumerate(perm))
    metadata = ((t % 2**32).to_bytes(4, 'little') + (counter % 65536).to_bytes(2, 'little') + b'\0\0' +
                bytes([3, 1, 200, 201, 202, 129, 35, code]) + b'\xc0\0\x01\x01')
    return b'\0\xd5\xbb' + metadata + payload


def raw_stream(duration=220000, tone=True, zero=False):
    frames = []
    for i, t in enumerate(range(0, duration + 1, 1000)):
        perm = (1, 2, 3) if i % 2 == 0 else (2, 1, 3)
        phase = 2 * math.pi * 31.25 * t / 1e6 if tone else None
        frames.append(record(t, i, perm, phase, zero))
    return b''.join(frames)


def deflated(raw):
    compressor = zlib.compressobj(wbits=-15)
    blob = compressor.compress(raw) + compressor.flush()
    entry = dict(method=8, compressed_size=len(blob), uncompressed_size=len(raw), crc32=zlib.crc32(raw) & 0xffffffff)
    return blob, entry, hashlib.sha256(blob).hexdigest()


def test_full_crc_and_exact_stream_boundaries():
    raw = raw_stream()
    blob, entry, sha = deflated(raw)
    assert inflate_member(blob, entry, sha) == raw
    with pytest.raises(ValueError, match='CRC'):
        inflate_member(blob, dict(entry, crc32=entry['crc32'] ^ 1), sha)
    extended = blob + b'not allowed tail'
    with pytest.raises(ValueError, match='trailing data'):
        inflate_member(extended, dict(entry, compressed_size=len(extended)), hashlib.sha256(extended).hexdigest())
    with pytest.raises(ValueError, match='partial|bounds'):
        parse_stream(raw[:-1])


def test_decompression_bomb_stops_at_output_cap():
    blob, entry, sha = deflated(b'x' * (1 << 20))
    with pytest.raises(ValueError, match='EOF'):
        inflate_member(blob, dict(entry, uncompressed_size=524288), sha)


def test_local_wraps_packet_permutation_and_ties():
    raw = (record(2**32 - 500, 65535) + record(500, 0, (2, 1, 3)) + record(500, 1) + record(99500, 2))
    stream = parse_stream(raw)
    assert stream.elapsed_us.tolist() == [0, 1000, 1000, 100000]
    assert np.array_equal(stream.canonical_i8[0], stream.canonical_i8[1])
    job = heavy_window(stream, 100000)
    assert job['grid_indices'][0] == 2 and job['grid_indices'][5] == 2 and job['grid_indices'][6] == -1
    assert job['grid_valid'].sum() == 7 and job['heavy_i8'][15] == 9
    with pytest.raises(ValueError, match='timestamp'):
        parse_stream(record(1000, 1) + record(900, 2))


def test_prefix_invariance_and_no_future_payload_or_duration_use():
    raw = raw_stream()
    stream = parse_stream(raw)
    arrays, jobs = all_windows(stream)
    assert prefix_invariance(stream, arrays['window_ends_us'], jobs)['checked_windows'] == 2
    changed = bytearray(raw)
    for offset in stream.offsets[102:-1]:
        changed[int(offset) + 23] ^= 32
    future = parse_stream(bytes(changed))
    assert np.array_equal(heavy_window(future, 100000)['heavy_i8'], jobs[0]['heavy_i8'])
    assert np.array_equal(heavy_window(future, 100000)['power15'], jobs[0]['power15'])
    assert np.array_equal(cheap_window(future, 100000), arrays['cheap_i32'][0])


def test_zero_energy_and_constant_signal_have_no_phantom_power():
    for zero in (False, True):
        stream = parse_stream(raw_stream(tone=False, zero=zero))
        result = heavy_window(stream, 100000)
        assert not result['power15'].any() and not result['heavy_i8'][:15].any()
        assert result['heavy_i8'][15] == (0 if zero else 127)
        assert result['counts']['FFT_API_invocations'] == 1 and result['counts']['FFT_transforms'] == 60


def test_cheap_zero_masks_driver_gaps_and_exact_rounding():
    assert round_even_ratio(5, 2) == 2 and round_even_ratio(7, 2) == 4
    frames = [bytearray(record(0, 1)), bytearray(record(1000, 4)), bytearray(record(2000, 4))]
    frames[1][13] = 0
    stream = parse_stream(b''.join(bytes(f) for f in frames))
    cue = cheap_window(stream, 100000)
    assert cue[:3].tolist() == [2, 2, 1] and cue[3:6].tolist() == [1, 2, 2]
    empty = cheap_window(stream, 200000)
    assert not empty.any()


def test_independent_unpackbits_and_direct_DFT_match_fixture():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import replay_widar_frontend as independent
    raw = raw_stream()
    stream = parse_stream(raw)
    canonical, headers, times = independent.decode(raw)
    assert np.array_equal(canonical, stream.canonical_i8) and np.array_equal(headers, stream.headers)
    assert np.array_equal(times, stream.elapsed_us)
    expected, _ = all_windows(stream)
    actual = independent.frontend(canonical, headers, times)
    # A seed was decoded in the preceding job's current packets, even if it
    # was never a seed before. Charge that duplicate decode on each later job.
    assert actual[6]['seed_duplicate_decode_calls'] == len(actual[0]) - 1
    for key, value in zip(('window_ends_us', 'cheap_i32', 'heavy_i8', 'power15', 'grid_indices', 'grid_valid'), actual[:6]):
        if key == 'power15':
            np.testing.assert_allclose(value, expected[key], rtol=0, atol=1e-10)
        else:
            assert np.array_equal(value, expected[key]), key


def test_explicit_larger_member_cap_preserves_old_default():
    raw = record(0, 1) * 2450
    encoder = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    compressed = encoder.compress(raw) + encoder.flush()
    entry = dict(compressed_size=len(compressed), uncompressed_size=len(raw),
                 method=8, crc32=zlib.crc32(raw) & 0xffffffff)
    digest = hashlib.sha256(compressed).hexdigest()
    with pytest.raises(ValueError, match='cap'):
        inflate_member(compressed, entry, digest)
    with pytest.raises(ValueError, match='cap'):
        parse_stream(raw)
    assert inflate_member(compressed, entry, digest, max_bytes=1048576) == raw
    assert len(parse_stream(raw, max_bytes=1048576).headers) == 2450
    for cap in (0, -1, 1048577):
        with pytest.raises(ValueError, match='cap'):
            inflate_member(compressed, entry, digest, max_bytes=cap)
