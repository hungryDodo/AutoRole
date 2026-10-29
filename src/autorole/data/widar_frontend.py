"""Bounded local-clock CSI reference frontend, with explicit causal windows."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import zlib

import numpy as np

from autorole.data.widar_csi import decode_first_record
from autorole.data.widar_headers import parse_frames

HEADER_KEYS = ('timestamp_low', 'bfee_count', 'Nrx', 'Ntx', 'rssi_a', 'rssi_b', 'rssi_c',
               'noise', 'agc', 'antenna_sel', 'csi_length', 'rate_n_flags')
CHEAP_COLUMNS = ('packet_count', 'inferred_driver_missing', 'counter_discontinuities',
                 'rssi_valid_a', 'rssi_valid_b', 'rssi_valid_c', 'rssi_mean_a', 'rssi_mean_b',
                 'rssi_mean_c', 'rssi_range_a', 'rssi_range_b', 'rssi_range_c', 'agc_mean')
HANN = .5 * (1 - np.cos(2 * np.pi * np.arange(100) / 99))
FREQUENCY_INDICES = np.arange(-7, 8) % 128


@dataclass
class Stream:
    raw: bytes
    headers: np.ndarray
    elapsed_us: np.ndarray
    offsets: np.ndarray
    canonical_i8: np.ndarray
    coverage_cutoff_us: int | None = None
    coverage_exact_endpoint: bool = False
    coverage_first_later_header: bool = False

    def prefix_at(self, end_us: int) -> 'Stream':
        count = int(np.searchsorted(self.elapsed_us, end_us, side='right'))
        cutoff = None if self.coverage_cutoff_us is None else min(self.coverage_cutoff_us, end_us)
        return replace(self, raw=self.raw[:int(self.offsets[count])], headers=self.headers[:count],
                       elapsed_us=self.elapsed_us[:count], offsets=self.offsets[:count + 1],
                       canonical_i8=self.canonical_i8[:count], coverage_cutoff_us=cutoff,
                       coverage_exact_endpoint=bool(cutoff == end_us and np.any(self.elapsed_us[:count] == end_us)),
                       coverage_first_later_header=False)


def _member_cap(max_bytes: int) -> int:
    if type(max_bytes) is not int or not 0 < max_bytes <= 1048576:
        raise ValueError('explicit member cap must be in 1..1048576 bytes')
    return max_bytes


def inflate_member(blob: bytes, entry: dict, expected_sha256: str, *, max_bytes: int = 524288) -> bytes:
    max_bytes = _member_cap(max_bytes)
    if len(blob) != entry['compressed_size'] or hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise ValueError('compressed member identity before interpretation')
    if entry['method'] != 8 or not 0 < entry['uncompressed_size'] <= max_bytes:
        raise ValueError('member method or uncompressed cap')
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    raw = decoder.decompress(blob, max_bytes)  # never flush or emit unbounded output
    if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise ValueError('full bounded DEFLATE EOF or trailing data')
    if len(raw) != entry['uncompressed_size'] or zlib.crc32(raw) & 0xffffffff != entry['crc32']:
        raise ValueError('full member size or CRC')
    return raw


def parse_stream(raw: bytes, *, max_bytes: int = 524288, cutoff_us: int | None = None) -> Stream:
    """Parse headers through first coverage, decoding CSI only through cutoff.

    Header-only first-pass coverage makes an insufficient cutoff fail without
    touching any numeric CSI payload past (or before) the retained prefix.
    """
    max_bytes = _member_cap(max_bytes)
    if not 0 < len(raw) <= max_bytes:
        raise ValueError('raw member cap')
    if cutoff_us is not None and (type(cutoff_us) is not int or cutoff_us <= 0):
        raise ValueError('positive cutoff')
    headers, times, frames, offsets = [], [], [], [0]
    pos = 0
    while pos < len(raw):
        if len(headers) >= 10000 or pos + 3 > len(raw):
            raise ValueError('record cap or trailing partial header')
        length = int.from_bytes(raw[pos:pos + 2], 'big')
        end = pos + 2 + length
        if not 1 <= length <= 4096 or end > len(raw):
            raise ValueError('complete frame bounds')
        frame = raw[pos:end]
        parsed = parse_frames(frame, max_records=1)
        if parsed['complete_records'] != 1 or parsed['records'][0]['code'] != 187:
            raise ValueError('full stream requires code187 records')
        meta = parsed['records'][0]
        if (meta['Nrx'], meta['Ntx']) != (3, 1):
            raise ValueError('common three-antenna single-stream input shape')
        row = [meta[k] for k in HEADER_KEYS]
        delta = 0 if not headers else (row[0] - headers[-1][0]) % 2**32
        if delta > 1000000:
            raise ValueError('local timestamp reset/order/gap qualification')
        times.append((times[-1] if times else 0) + delta)
        headers.append(row)
        frames.append(frame)
        offsets.append(end)
        if cutoff_us is not None and times[-1] > cutoff_us:
            break
        pos = end
    elapsed=np.asarray(times,np.int64);keep=len(headers)
    exact=later=False
    if cutoff_us is not None:
        exact=bool(np.any(elapsed==cutoff_us));later=bool(np.any(elapsed>cutoff_us))
        if not (exact or later):raise ValueError('insufficient cutoff coverage')
        keep=int(np.searchsorted(elapsed,cutoff_us,side='right'))
    values=[]
    for frame in frames[:keep]:
        decoded=decode_first_record(frame)
        values.append(np.asarray(decoded['canonical_pairs'],np.int8).reshape(30,3,2).transpose(1,0,2))
    prefix_raw=raw[:offsets[keep]]
    return Stream(prefix_raw,np.asarray(headers[:keep],np.int64),elapsed[:keep],np.asarray(offsets[:keep+1],np.int32),
                  np.asarray(values,np.int8),cutoff_us,exact,later)


def windows_through(stream: Stream, deadline: int) -> np.ndarray:
    """Explicit closed 100 ms endpoints, including a sparse final interval."""
    if type(deadline) is not int or deadline <= 0 or deadline % 100000:
        raise ValueError('deadline')
    covered = stream.coverage_cutoff_us if stream.coverage_cutoff_us is not None else (int(stream.elapsed_us[-1]) if len(stream.elapsed_us) else 0)
    if covered < deadline:
        raise ValueError('deadline coverage')
    return np.arange(1,deadline//100000+1,dtype=np.int64)*100000


def round_even_ratio(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        return 0
    whole, remainder = divmod(int(numerator), int(denominator))
    return whole + int(2 * remainder > denominator or (2 * remainder == denominator and whole % 2))


def cheap_window(stream: Stream, end_us: int) -> np.ndarray:
    if end_us <= 0 or end_us % 100000:
        raise ValueError('closed positive 100ms endpoint')
    indices = np.flatnonzero((stream.elapsed_us > end_us - 100000) & (stream.elapsed_us <= end_us))
    rows = stream.headers[indices]
    missing = discontinuities = 0
    for i in indices:
        if i:
            delta = (int(stream.headers[i, 1]) - int(stream.headers[i - 1, 1])) % 65536
            if 1 <= delta <= 32767:
                missing += delta - 1
            else:
                discontinuities += 1
    counts, means, ranges = [], [], []
    for channel in range(3):
        raw = [int(v) for v in rows[:, 4 + channel] if v != 0]
        counts.append(len(raw))
        means.append(round_even_ratio(sum(raw), len(raw)))
        ranges.append(max(raw) - min(raw) if raw else 0)
    return np.asarray([len(indices), missing, discontinuities] + counts + means + ranges +
                      [round_even_ratio(sum(int(v) for v in rows[:, 8]), len(rows))], np.int32)


def packet_feature(frame: bytes) -> tuple[np.ndarray, bool]:
    # This decoding is deliberately executed per selected job packet, including
    # its repeated opaque seed, even though the audit also retains decoded arrays.
    decoded = decode_first_record(frame)
    v = np.asarray(decoded['canonical_pairs'], np.float64).reshape(30, 3, 2).transpose(1, 0, 2)
    energy = float(np.sum(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]))
    z = np.zeros(60, np.complex128)
    if energy == 0:
        return z, False
    ar, ai, br, bi = v[1:, :, 0], v[1:, :, 1], v[:1, :, 0], v[:1, :, 1]
    z.real = ((ar * br + ai * bi) / energy).reshape(60)
    z.imag = ((ai * br - ar * bi) / energy).reshape(60)
    return z, True


def heavy_window(stream: Stream, end_us: int) -> dict:
    if end_us <= 0 or end_us % 100000:
        raise ValueError('closed positive 100ms endpoint')
    start = end_us - 100000
    lo = int(np.searchsorted(stream.elapsed_us, start, side='right'))
    hi = int(np.searchsorted(stream.elapsed_us, end_us, side='right'))
    seed = lo - 1
    job = ([seed] if seed >= 0 else []) + list(range(lo, hi))
    if not job or len(job) > 512:
        raise ValueError('selected job raw-record bound')
    decoded = {}
    nonzero = 0
    for i in job:
        z, valid = packet_feature(stream.raw[int(stream.offsets[i]):int(stream.offsets[i + 1])])
        decoded[i] = (z, valid)
        nonzero += int(valid)
    grid = end_us - 99000 + np.arange(100, dtype=np.int64) * 1000
    hold = np.searchsorted(stream.elapsed_us, grid, side='right') - 1
    valid = np.zeros(100, bool)
    held = np.zeros((60, 100), np.complex128)
    for j, i in enumerate(hold):
        if i >= 0 and grid[j] - stream.elapsed_us[i] <= 5000:
            z, ok = decoded[int(i)]
            if ok:
                held[:, j] = z
                valid[j] = True
    centered = np.zeros_like(held)
    if valid.any():
        past = held[:, valid]
        difference = past - past[:, :1]
        centered[:, valid] = difference - difference.mean(axis=1, keepdims=True)
    tapered = centered * HANN[None, :]
    spectrum = np.fft.fft(tapered, n=128, axis=1)
    chosen = spectrum[:, FREQUENCY_INDICES]
    power = np.sum(chosen.real * chosen.real + chosen.imag * chosen.imag, axis=0)
    total = float(power.sum())
    q = np.zeros(16, np.int8)
    if total > 0:
        q[:15] = np.rint(127 * power / total).astype(np.int8)
    q[15] = round_even_ratio(127 * int(valid.sum()), 100)
    counts = dict(packet_decode_calls=len(job), decoded_scalar_components=180 * len(job),
                  positive_energy_packets=nonzero, energy_real_multiplications=180 * len(job),
                  energy_real_additions=179 * len(job), conjugate_real_multiplications=240 * nonzero,
                  conjugate_real_addsubtract=120 * nonzero, normalization_real_divisions=120 * nonzero,
                  FFT_length=128, FFT_transforms=60, FFT_API_invocations=1, taper_real_multiplications=12000)
    return dict(heavy_i8=q, power15=power, grid_indices=np.where(valid, hold, -1).astype(np.int32),
                grid_valid=valid.astype(np.uint8), packet_indices=np.asarray(job, np.int32), counts=counts,
                named_working_array_bytes=dict(held=held.nbytes, centered=centered.nbytes,
                    tapered=tapered.nbytes, spectrum=spectrum.nbytes, selected_spectrum=chosen.nbytes,
                    output_int8=q.nbytes, power15=power.nbytes))


def all_windows(stream: Stream) -> tuple[dict, list[dict]]:
    ends = np.arange(1, int(stream.elapsed_us[-1]) // 100000 + 1, dtype=np.int64) * 100000
    cheap, heavy, powers, indices, masks, jobs = [], [], [], [], [], []
    for end in ends:
        cheap.append(cheap_window(stream, int(end)))
        job = heavy_window(stream, int(end))
        heavy.append(job['heavy_i8']); powers.append(job['power15'])
        indices.append(job['grid_indices']); masks.append(job['grid_valid']); jobs.append(job)
    arrays = dict(canonical_i8=stream.canonical_i8, headers=stream.headers, elapsed_us=stream.elapsed_us,
                  offsets=stream.offsets, window_ends_us=ends,
                  cheap_i32=np.asarray(cheap, np.int32).reshape(-1, 13),
                  heavy_i8=np.asarray(heavy, np.int8).reshape(-1, 16),
                  power15=np.asarray(powers, np.float64).reshape(-1, 15),
                  grid_indices=np.asarray(indices, np.int32).reshape(-1, 100),
                  grid_valid=np.asarray(masks, np.uint8).reshape(-1, 100))
    return arrays, jobs


def prefix_invariance(stream: Stream, ends: np.ndarray, jobs: list[dict]) -> dict:
    checks = 0
    for end, expected in zip(ends, jobs):
        prefix = stream.prefix_at(int(end))
        actual = heavy_window(prefix, int(end))
        if not np.array_equal(cheap_window(prefix, int(end)), cheap_window(stream, int(end))):
            raise ValueError('cheap future dependence')
        for key in ('heavy_i8', 'power15', 'grid_indices', 'grid_valid', 'packet_indices'):
            if not np.array_equal(actual[key], expected[key]):
                raise ValueError('heavy future dependence: ' + key)
        checks += 1
    return dict(complete=True, checked_windows=checks, exact_float_and_integer_prefix_invariance=True)
