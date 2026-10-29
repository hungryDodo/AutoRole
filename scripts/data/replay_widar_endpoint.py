"""Independent bounded-prefix proof for the Widar one-second endpoint preparation."""
from __future__ import annotations

import zlib

import numpy as np

from replay_widar_frontend import decode


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inflate(compressed, entry, *, cap=1 << 20):
    """Inflate a complete member with independent EOF, size, and CRC checks."""
    require(isinstance(compressed, (bytes, bytearray)) and 0 < cap <= 1 << 20, "bounded compressed member")
    require(len(compressed) == entry.get("compressed_size") and entry.get("compression_method", entry.get("method", 8)) == 8,
            "DEFLATE member descriptor")
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    raw = decoder.decompress(bytes(compressed), cap)
    require(decoder.eof and not decoder.unconsumed_tail and not decoder.unused_data and len(raw) <= cap, "DEFLATE EOF/cap")
    size = entry.get("uncompressed_size", entry.get("size")); crc = entry.get("crc32", entry.get("crc"))
    require(size == len(raw) and int(crc) == (zlib.crc32(raw) & 0xffffffff), "member size/CRC")
    return raw


def _header(frame):
    require(len(frame) >= 23 and frame[2] == 187, "code187 frame")
    body = frame[3:]
    require(len(body) >= 20, "header body")
    value = lambda offset, size, signed=False: int.from_bytes(body[offset:offset + size], "little", signed=signed)
    values = [value(0, 4), value(4, 2), body[8], body[9], body[10], body[11], body[12], value(13, 1, True), body[14], body[15], value(16, 2), value(18, 2)]
    nrx, ntx, csi = values[2], values[3], values[10]
    expected = (30 * (nrx * ntx * 16 + 3) + 7) // 8
    require((nrx, ntx) == (3, 1) and csi == expected and len(body) == 20 + csi, "CSI frame shape")
    return values


def isolate_prefix(raw, deadline_us):
    """Scan framing/header timestamps only, retaining no CSI beyond the deadline."""
    require(isinstance(raw, (bytes, bytearray)) and deadline_us == 1_000_000, "fixed endpoint")
    position = 0; elapsed = 0; previous = None; offsets = []; first_future = None; kept = 0
    while position < len(raw):
        require(position + 3 <= len(raw), "trailing prefix frame")
        length = int.from_bytes(raw[position:position + 2], "big"); end = position + 2 + length
        require(1 <= length <= 4096 and end <= len(raw), "bounded frame")
        header = _header(raw[position:end])
        if previous is not None:
            delta = (header[0] - previous) & 0xffffffff
            require(delta <= 1_000_000, "timestamp delta")
            elapsed += delta
        if elapsed > deadline_us:
            first_future = dict(elapsed_us=int(elapsed), offset=int(position), timestamp_low=int(header[0]))
            break
        offsets.append(position); kept += 1; previous = header[0]; position = end
    require(kept > 0 and (first_future is not None or elapsed == deadline_us), "endpoint header coverage")
    offsets.append(position)
    return bytes(raw[:position]), np.asarray(offsets, np.int32), first_future


def _rne_div(total, count):
    if not count:
        return 0
    quotient, remainder = divmod(int(total), int(count))
    return quotient + int(2 * remainder > count or (2 * remainder == count and quotient % 2))


def frontend(canonical, headers, elapsed_us):
    """Direct DFT frontend on exactly the fixed first ten closed windows."""
    canonical = np.asarray(canonical); headers = np.asarray(headers); times = np.asarray(elapsed_us)
    require(canonical.dtype == np.int8 and canonical.ndim == 4 and canonical.shape[1:] == (3, 30, 2), "canonical prefix")
    require(headers.dtype == np.int64 and headers.shape == (len(canonical), 12) and times.dtype == np.int64 and times.shape == (len(canonical),), "header/time prefix")
    ends = np.arange(1, 11, dtype=np.int64) * 100000
    require(times[0] == 0 and times[-1] <= ends[-1] and np.all(np.diff(times) >= 0), "bounded local timeline")
    previous = np.r_[headers[0, 1], headers[:-1, 1]]; delta = (headers[:, 1] - previous) & 0xffff
    missing = np.where((delta >= 1) & (delta <= 32767), delta - 1, 0); discontinuity = (delta == 0) | (delta > 32767); discontinuity[0] = False
    real = canonical[..., 0].astype(np.int64); imag = canonical[..., 1].astype(np.int64); energy = np.sum(real * real + imag * imag, axis=(1, 2))
    response = real.astype(np.float64) + 1j * imag.astype(np.float64); normalized = np.zeros((len(response), 60), np.complex128); positive = energy > 0
    normalized[positive] = (response[positive, 1:, :] * np.conj(response[positive, :1, :]) / energy[positive, None, None]).reshape(int(positive.sum()), 60)
    taper = .5 * (1 - np.cos(2 * np.pi * np.arange(100) / 99)); bins = np.arange(-7, 8); basis = np.exp(-2j * np.pi * np.outer(bins, np.arange(100)) / 128)
    cheap = []; heavy = []; power = []; grid_indices = []; grid_valid = []; plans = []; seen = set()
    for end in ends:
        current = np.flatnonzero((times > end - 100000) & (times <= end))
        row = headers[current]; nonzero = row[:, 4:7] != 0
        means = np.asarray([_rne_div(row[nonzero[:, i], 4 + i].sum(), nonzero[:, i].sum()) for i in range(3)])
        ranges = np.asarray([row[nonzero[:, i], 4 + i].max() - row[nonzero[:, i], 4 + i].min() if nonzero[:, i].any() else 0 for i in range(3)])
        cheap.append(np.r_[len(current), missing[current].sum(), discontinuity[current].sum(), nonzero.sum(0), means, ranges, _rne_div(row[:, 8].sum(), len(row))])
        seed = int(np.searchsorted(times, end - 100000, side="right") - 1); require(seed >= 0 and len(current) + 1 <= 512, "job roster")
        packet_indices = np.r_[seed, current].astype(np.int32); positive_count = int(positive[packet_indices].sum())
        counters = dict(packet_decode_calls=int(len(packet_indices)), decoded_scalar_components=180 * int(len(packet_indices)),
            positive_energy_packets=positive_count, energy_real_multiplications=180 * int(len(packet_indices)),
            energy_real_additions=179 * int(len(packet_indices)), conjugate_real_multiplications=240 * positive_count,
            conjugate_real_addsubtract=120 * positive_count, normalization_real_divisions=120 * positive_count,
            FFT_length=128, FFT_transforms=60, FFT_API_invocations=1, taper_real_multiplications=12000)
        plans.append(dict(end_us=int(end), seed_index=seed, packet_indices=packet_indices.tolist(), seed_redecode=int(seed in seen), counts=counters))
        seen.update(packet_indices.tolist())
        grid = end - 99000 + 1000 * np.arange(100); held = np.searchsorted(times, grid, side="right") - 1; good = held >= 0; safe = np.maximum(held, 0)
        good &= (grid - times[safe] <= 5000) & positive[safe]; grid_indices.append(np.where(good, held, -1).astype(np.int32)); grid_valid.append(good.astype(np.uint8))
        series = np.zeros((100, 60), np.complex128)
        if good.any():
            values = normalized[safe[good]]; difference = values - values[0]; centered = difference - difference.mean(0); centered[:, np.all(difference == 0, axis=0)] = 0; series[good] = centered
        spectrum = basis @ (series * taper[:, None]); powers = np.sum(spectrum.real * spectrum.real + spectrum.imag * spectrum.imag, axis=1); power.append(powers)
        total = powers.sum(); quantized = np.zeros(15, np.int8) if total == 0 else np.rint(127 * powers / total).astype(np.int8); heavy.append(np.r_[quantized, np.int8(_rne_div(127 * good.sum(), 100))])
    counts = dict(heavy_jobs=10, heavy_packet_decode_calls=sum(plan["counts"]["packet_decode_calls"] for plan in plans),
        seed_duplicate_decode_calls=sum(plan["seed_redecode"] for plan in plans), direct_DFT60x128_calls=600,
        zero_energy_packets=int((~positive).sum()), positive_energy_packets=int(positive.sum()),
        repeated_job_positive_energy_packets=sum(plan["counts"]["positive_energy_packets"] for plan in plans))
    return dict(window_ends_us=ends, cheap_i32=np.asarray(cheap, np.int32), heavy_i8=np.asarray(heavy, np.int8), power15=np.asarray(power, np.float64),
        grid_indices=np.asarray(grid_indices, np.int32), grid_valid=np.asarray(grid_valid, np.uint8), plans=plans, counts=counts)


def _exact(actual, expected, key):
    require(key in expected, "production key " + key); target = np.asarray(expected[key])
    require(actual.dtype == target.dtype and actual.shape == target.shape and np.array_equal(actual, target), "exact " + key)


def prove_member(compressed, entry, arrays, jobs, deadline_us=1_000_000):
    """Return compact independent proofs; caller owns retention and any suffix checks."""
    raw = inflate(compressed, entry); prefix, offsets, future = isolate_prefix(raw, deadline_us)
    canonical, headers, elapsed = decode(prefix)  # Existing independent packet unpacker sees only prefix bytes.
    own = frontend(canonical, headers, elapsed)
    for key, value in (("canonical_i8", canonical), ("headers", headers), ("elapsed_us", elapsed), ("offsets", offsets),
                       ("window_ends_us", own["window_ends_us"]), ("cheap_i32", own["cheap_i32"]), ("heavy_i8", own["heavy_i8"]),
                       ("grid_indices", own["grid_indices"]), ("grid_valid", own["grid_valid"])):
        _exact(value, arrays, key)
    target = np.asarray(arrays["power15"]); require(target.dtype == np.float64 and target.shape == own["power15"].shape and np.max(np.abs(own["power15"] - target)) <= 1e-10, "power15")
    require(isinstance(jobs, (list, tuple)) and len(jobs) >= 10, "production job roster")
    selected = own["plans"]
    for index, plan in enumerate(selected):
        job = jobs[index]; require(np.asarray(job["packet_indices"], np.int32).tolist() == plan["packet_indices"], "job packet indices")
        for key, value in plan["counts"].items():
            require(int(job["counts"][key]) == value, "job count " + key)
    return dict(flags=dict(member_DEFLATE_EOF_size_CRC=True, endpoint_header_covered=True, no_future_CSI_decoded=True,
        canonical_headers_times_offsets_exact=True, frontend_integer_arrays_exact=True, power15_abs_error_le_1e_minus_10=True,
        first10_job_rosters_exact=True), counts=own["counts"], first_future_header=future,
        prefix_records=int(len(elapsed)), prefix_bytes=int(len(prefix)), selected_job_indices=list(range(10)),
        maximum_power15_abs_error=float(np.max(np.abs(own["power15"] - target))) if target.size else 0.0)
