"""Bounded ZIP metadata and Intel CSI Tool framing; never decode CSI samples."""
from __future__ import annotations

import struct
import zlib


def _directory_bounds(value: dict, boundary: int) -> dict:
    if not 0 < value["entries"] <= 50_000 or not 0 < value["size"] <= 4 << 20:
        raise ValueError("directory count or size cap")
    if value["offset"] < 0 or value["offset"] + value["size"] != boundary:
        raise ValueError("directory boundary")
    return value


def find_eocd(tail: bytes, tail_offset: int, total: int) -> dict:
    if tail_offset < 0 or tail_offset + len(tail) != total:
        raise ValueError("tail identity")
    pos = len(tail)
    while True:
        pos = tail.rfind(b"PK\x05\x06", 0, pos)
        if pos < 0:
            raise ValueError("EOCD absent")
        if pos + 22 <= len(tail):
            fields = struct.unpack_from("<4s4H2LH", tail, pos)
            if pos + 22 + fields[-1] == len(tail):
                break
    _, disk, cdisk, count_disk, count, size, offset, _ = fields
    if disk or cdisk or count_disk != count:
        raise ValueError("multi-disk archive")
    value = dict(eocd_offset=tail_offset + pos, entries=count, size=size, offset=offset,
                 zip64=count == 0xffff or size == 0xffffffff or offset == 0xffffffff)
    if not value["zip64"]:
        return _directory_bounds(value, value["eocd_offset"])
    if pos < 20 or tail[pos - 20:pos - 16] != b"PK\x06\x07":
        raise ValueError("ZIP64 locator absent")
    _, disk, record_offset, disks = struct.unpack_from("<4sLQL", tail, pos - 20)
    if disk or disks != 1 or not 0 <= record_offset < value["eocd_offset"] - 20:
        raise ValueError("ZIP64 locator bounds")
    value["zip64_record_offset"] = record_offset
    return value


def resolve_zip64(raw: bytes, record_offset: int, locator: dict) -> dict:
    if len(raw) < 56 or raw[:4] != b"PK\x06\x06":
        raise ValueError("ZIP64 record header")
    _, length, _, _, disk, cdisk, count_disk, count, size, offset = struct.unpack_from("<4sQ2H2L4Q", raw)
    if not 44 <= length <= 1012 or len(raw) < 12 + length:
        raise ValueError("ZIP64 record cap or truncation")
    if (disk or cdisk or count_disk != count
            or record_offset != locator["zip64_record_offset"]
            or record_offset + 12 + length != locator["eocd_offset"] - 20):
        raise ValueError("ZIP64 record identity")
    value = dict(locator, entries=count, size=size, offset=offset)
    return _directory_bounds(value, record_offset)


def _extras(raw: bytes) -> dict[int, bytes]:
    result, pos = {}, 0
    while pos < len(raw):
        if pos + 4 > len(raw):
            raise ValueError("truncated extra header")
        tag, size = struct.unpack_from("<HH", raw, pos)
        pos += 4
        if pos + size > len(raw) or tag in result:
            raise ValueError("truncated or duplicate extra field")
        result[tag] = raw[pos:pos + size]
        pos += size
    return result


def _zip64_fields(extra: dict[int, bytes], values: tuple[int, ...], widths: tuple[int, ...]) -> list[int]:
    raw, pos, result = extra.get(1, b""), 0, []
    for value, width in zip(values, widths):
        if value == (1 << (width * 8)) - 1:
            field_width = 4 if width == 2 else 8  # disk-start marker is uint16, ZIP64 field uint32
            if pos + field_width > len(raw):
                raise ValueError("missing ZIP64 extra value")
            value = int.from_bytes(raw[pos:pos + field_width], "little")
            pos += field_width
        result.append(value)
    return result


def _name(raw: bytes, flags: int) -> str:
    value = raw.decode("utf-8" if flags & 0x800 else "cp437")
    if (not value or value.startswith("/") or "\\" in value or "\x00" in value
            or ":" in value or ".." in value.split("/")):
        raise ValueError("unsafe member path")
    return value


def parse_directory(raw: bytes, locator: dict, total: int) -> list[dict]:
    boundary = locator.get("zip64_record_offset", locator["eocd_offset"])
    _directory_bounds(locator, boundary)
    if len(raw) != locator["size"] or boundary >= total:
        raise ValueError("directory body identity")
    pos, rows, names = 0, [], set()
    for _ in range(locator["entries"]):
        if pos + 46 > len(raw) or raw[pos:pos + 4] != b"PK\x01\x02":
            raise ValueError("central header")
        f = struct.unpack_from("<4s6H3L5H2L", raw, pos)
        flags, method, crc, compressed, uncompressed = f[3], f[4], f[7], f[8], f[9]
        nlen, xlen, clen, disk, local = f[10], f[11], f[12], f[13], f[16]
        end = pos + 46 + nlen + xlen + clen
        if end > len(raw) or flags & 0x41 or method not in (0, 8):
            raise ValueError("entry bounds, encryption or method")
        name = _name(raw[pos + 46:pos + 46 + nlen], flags)
        extra = _extras(raw[pos + 46 + nlen:pos + 46 + nlen + xlen])
        # APPNOTE: uncompressed size, compressed size, local offset, disk start.
        uncompressed, compressed, local, disk = _zip64_fields(
            extra, (uncompressed, compressed, local, disk), (4, 4, 4, 2))
        if disk or name in names or (method == 0 and compressed != uncompressed):
            raise ValueError("disk, duplicate name or STORED size")
        minimum_end = local + 30 + nlen + compressed
        if local < 0 or minimum_end > locator["offset"]:
            raise ValueError("member crosses directory")
        names.add(name)
        rows.append(dict(name=name, flags=flags, method=method, crc32=crc,
                         compressed_size=compressed, uncompressed_size=uncompressed,
                         local_offset=local, minimum_end=minimum_end))
        pos = end
    if pos != len(raw):
        raise ValueError("directory trailing bytes")
    ordered = sorted(rows, key=lambda r: r["local_offset"])
    if any(a["minimum_end"] > b["local_offset"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("overlapping local member bounds")
    return rows


def local_header_length(fixed: bytes) -> int:
    if len(fixed) != 30 or fixed[:4] != b"PK\x03\x04":
        raise ValueError("local header")
    nlen, xlen = struct.unpack_from("<HH", fixed, 26)
    size = 30 + nlen + xlen
    if size > 8192:
        raise ValueError("local header cap")
    return size


def validate_local(full: bytes, entry: dict) -> int:
    size = local_header_length(full[:30])
    if len(full) != size:
        raise ValueError("local header byte count")
    f = struct.unpack_from("<4s5H3L2H", full)
    flags, method, crc, compressed, uncompressed, nlen = f[2], f[3], f[6], f[7], f[8], f[9]
    if flags & 0x41 or flags != entry["flags"] or method != entry["method"]:
        raise ValueError("local flags or method")
    if _name(full[30:30 + nlen], flags) != entry["name"]:
        raise ValueError("local member name")
    extra = _extras(full[30 + nlen:])
    uncompressed, compressed = _zip64_fields(extra, (uncompressed, compressed), (4, 4))
    for actual, expected in ((crc, entry["crc32"]), (compressed, entry["compressed_size"]),
                             (uncompressed, entry["uncompressed_size"])):
        if actual != expected and not (flags & 8 and actual == 0):
            raise ValueError("local size or CRC differs from directory")
    return size


def decompress_prefix(compressed: bytes, method: int, limit: int) -> tuple[bytes, dict]:
    if not 0 < limit <= 131072 or method not in (0, 8):
        raise ValueError("decompression cap or method")
    if method == 0:
        output = compressed[:limit]
        return output, dict(stream_eof=None, compressed_consumed=len(output),
                            prefix_capped=len(compressed) >= limit, full_member_CRC_verified=False)
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    output = decoder.decompress(compressed, limit)  # no flush or unbounded decompression
    return output, dict(stream_eof=decoder.eof,
                        compressed_consumed=len(compressed) - len(decoder.unconsumed_tail) - len(decoder.unused_data),
                        prefix_capped=len(output) == limit,
                        full_member_CRC_verified=False)


def selected_payload_start(entry: dict, header_bytes: int, boundary: int) -> int:
    """Check the actual selected local span, including all local extra bytes."""
    start = entry["local_offset"] + header_bytes
    if not 30 <= header_bytes <= 8192 or start + entry["compressed_size"] > boundary:
        raise ValueError("selected compressed member crosses actual local boundary")
    return start


def parse_frames(raw: bytes, max_records: int = 64, max_field_bytes: int = 4096) -> dict:
    if not 0 <= max_records <= 64 or not 1 <= max_field_bytes <= 4096:
        raise ValueError("record count or field cap")
    pos, rows = 0, []
    while len(rows) < max_records and pos + 3 <= len(raw):
        length = int.from_bytes(raw[pos:pos + 2], "big")
        if not 1 <= length <= max_field_bytes:
            raise ValueError("record field length")
        end, code = pos + 2 + length, raw[pos + 2]
        if end > len(raw):
            break
        row = dict(index=len(rows), offset=pos, field_length=length, code=code)
        if code == 187:
            body = raw[pos + 3:end]
            if len(body) < 20:
                raise ValueError("short BFee metadata")
            fields = struct.unpack_from("<IH2xBBBBBbBBHH", body)
            keys = ("timestamp_low", "bfee_count", "Nrx", "Ntx", "rssi_a", "rssi_b", "rssi_c",
                    "noise", "agc", "antenna_sel", "csi_length", "rate_n_flags")
            row.update(zip(keys, fields))
            nrx, ntx = row["Nrx"], row["Ntx"]
            if not (1 <= nrx <= 3 and 1 <= ntx <= 3):
                raise ValueError("receiver/transmitter dimension")
            expected = (30 * (nrx * ntx * 16 + 3) + 7) // 8
            if row["csi_length"] != expected or len(body) != 20 + expected:
                raise ValueError("CSI encoded byte count")
        rows.append(row)
        pos = end
    return dict(records=rows, complete_records=len(rows), consumed_bytes=pos,
                trailing_prefix_bytes=len(raw) - pos)
