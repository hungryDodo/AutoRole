"""Exact raw CSI integers from one Intel record; no calibration or inference."""
from __future__ import annotations

from autorole.data.widar_headers import parse_frames


def decode_first_record(raw: bytes) -> dict:
    """Decode only frame0, preserving wire and canonical antenna axes.

    Pair lists use MATLAB column-major [Ntx,Nrx,30]: Tx is fastest,
    then Rx, then subcarrier. The three leading bits per subcarrier and
    final unused bits are opaque padding, not assumed zero.
    """
    frames = parse_frames(raw, max_records=1)
    if frames['complete_records'] != 1 or frames['records'][0]['code'] != 187:
        raise ValueError('first record must be complete code187, no search/fallback')
    meta = frames['records'][0]
    nrx, ntx = meta['Nrx'], meta['Ntx']
    end = frames['consumed_bytes']
    payload = raw[23:end]  # two-byte length, code, twenty metadata bytes
    if len(payload) != meta['csi_length']:
        raise ValueError('payload identity')
    used_bits = 30 * (3 + 16 * nrx * ntx)
    tail_bits = 8 * len(payload) - used_bits
    if not 0 <= tail_bits < 8:
        raise ValueError('payload bit count')
    perm = [1] if nrx == 1 else [((meta['antenna_sel'] >> (2 * rx)) & 3) + 1 for rx in range(nrx)]
    if sorted(perm) != list(range(1, nrx + 1)):
        raise ValueError('invalid antenna permutation, no silent fallback')
    stream = int.from_bytes(payload, 'little')
    wire = []
    for subcarrier in range(30):
        start = subcarrier * (3 + 16 * nrx * ntx) + 3
        for channel in range(nrx * ntx):
            word = (stream >> (start + 16 * channel)) & 0xffff
            real, imag = word & 255, word >> 8
            wire.append([real - 256 if real >= 128 else real,
                         imag - 256 if imag >= 128 else imag])
    canonical = [[0, 0] for _ in wire]
    for subcarrier in range(30):
        for rx in range(nrx):
            for tx in range(ntx):
                source = subcarrier * nrx * ntx + rx * ntx + tx
                destination = subcarrier * nrx * ntx + (perm[rx] - 1) * ntx + tx
                canonical[destination] = wire[source].copy()
    return dict(shape=[ntx, nrx, 30], perm_one_based=perm, raw_pairs=wire,
                canonical_pairs=canonical, padding_bits=tail_bits, record_length_bytes=end)
