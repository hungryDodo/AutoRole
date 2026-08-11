"""Strict structural identity extraction for signed MCUboot fleet artifacts."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import struct

from intelhex import IntelHex


_HEADER = struct.Struct("<IIHHIIBBHII")
_MAGIC = 0x96F3B83D
_TLV_MAGIC = 0x6907
_PROTECTED_MAGIC = 0x6908
_SHA256_TLV = 0x10
_SIGNATURE_LENGTHS = {0x20: 256, 0x22: 64}


def _artifact_bytes(source: bytes, suffix: str) -> bytes:
    suffix = suffix.lower()
    if suffix not in {".hex", ".bin"}:
        raise ValueError("MCUboot artifact must be a signed .hex or .bin file")
    if suffix == ".bin":
        return source
    try:
        image = IntelHex(StringIO(source.decode("ascii")))
    except Exception as exc:
        raise ValueError("invalid signed Intel HEX artifact") from exc
    segments = image.segments()
    if len(segments) != 1:
        raise ValueError("signed MCUboot HEX must contain one contiguous image segment")
    start, end = segments[0]
    return image.tobinarray(start=start, size=end - start).tobytes()


def _entries(data: bytes, start: int, total: int, magic: int) -> list[tuple[int, bytes]]:
    end = start + total
    if total < 4 or end > len(data):
        raise ValueError("MCUboot TLV range is truncated")
    observed_magic, observed_total = struct.unpack_from("<HH", data, start)
    if observed_magic != magic or observed_total != total:
        raise ValueError("MCUboot TLV header is invalid")
    cursor = start + 4
    result: list[tuple[int, bytes]] = []
    while cursor < end:
        if cursor + 4 > end:
            raise ValueError("MCUboot TLV entry header is truncated")
        entry_type, pad, length = struct.unpack_from("<BBH", data, cursor)
        if pad != 0 or cursor + 4 + length > end:
            raise ValueError("MCUboot TLV entry is invalid")
        cursor += 4
        result.append((entry_type, data[cursor : cursor + length]))
        cursor += length
    if cursor != end:
        raise ValueError("MCUboot TLV length is inconsistent")
    return result


def validated_mcuboot_binary(source: bytes, suffix: str) -> tuple[bytes, str]:
    """Decode source bytes and return exact MCUboot binary plus its SHA TLV.

    This validates format and signature-TLV shape only.  It does not establish a
    trusted public key or cryptographically verify the signature.
    """

    if not isinstance(source, bytes) or not isinstance(suffix, str):
        raise TypeError("MCUboot source and suffix must be built-in bytes and str")
    data = _artifact_bytes(source, suffix)
    if len(data) < _HEADER.size:
        raise ValueError("MCUboot header is truncated")
    fields = _HEADER.unpack_from(data)
    magic, _, header_size, protected_size, image_size, *_ = fields
    if magic != _MAGIC or header_size < _HEADER.size or image_size <= 0:
        raise ValueError("MCUboot header is invalid")
    image_end = header_size + image_size
    if image_end > len(data):
        raise ValueError("MCUboot payload is truncated")
    cursor = image_end
    if protected_size:
        _entries(data, cursor, protected_size, _PROTECTED_MAGIC)
        cursor += protected_size
    if cursor + 4 > len(data):
        raise ValueError("MCUboot signature TLV is missing")
    tlv_magic, tlv_total = struct.unpack_from("<HH", data, cursor)
    if tlv_magic != _TLV_MAGIC:
        raise ValueError("MCUboot signature TLV header is invalid")
    entries = _entries(data, cursor, tlv_total, _TLV_MAGIC)
    if cursor + tlv_total != len(data):
        raise ValueError("MCUboot artifact contains trailing or omitted bytes")
    digests = [value for entry_type, value in entries if entry_type == _SHA256_TLV]
    signatures = [
        (entry_type, value)
        for entry_type, value in entries
        if entry_type in _SIGNATURE_LENGTHS
    ]
    if len(digests) != 1 or len(digests[0]) != 32:
        raise ValueError("MCUboot artifact must contain one 32-byte SHA-256 TLV")
    if len(signatures) != 1:
        raise ValueError("MCUboot artifact must contain one supported signature TLV")
    signature_type, signature = signatures[0]
    if len(signature) != _SIGNATURE_LENGTHS[signature_type]:
        raise ValueError("MCUboot signature TLV has an invalid length")
    return data, digests[0].hex()


def mcuboot_image_sha256(path: str | Path) -> str:
    """Return the unique SHA-256 TLV from a structurally signed MCUboot image."""

    artifact = Path(path)
    _, digest = validated_mcuboot_binary(artifact.read_bytes(), artifact.suffix)
    return digest


__all__ = ["mcuboot_image_sha256", "validated_mcuboot_binary"]
