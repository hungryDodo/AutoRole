"""Pure validation contract for bounded UCI251 HTTP range responses.

This module performs no request, body read, archive access, or provenance
claim.  A transfer driver supplies response metadata only after it has chosen
to make a request.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from scripts.data.acquire_gas_full_archive import URL


MAX_BYTES = 8 << 30
MAX_OBJECT_BYTES = MAX_BYTES - 1
CHUNK_BYTES = 32 << 20
MAX_REQUESTS = 257
MIN_FREE = 9 << 30
WALL_SECONDS = 7200
SOCKET_TIMEOUT = 120

_RANGE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)\Z")
_DECIMAL = re.compile(r"0|[1-9][0-9]*\Z")
_IDENTITY = frozenset(("content-range", "etag", "content-length", "transfer-encoding", "content-encoding", "content-type"))


def _fail(message):
    raise ValueError("gas range protocol: " + message)


def _integer(value, name):
    if type(value) is not int or value < 0: _fail(name)
    return value


def _etag(value):
    if type(value) is not str or len(value) > 256 or value.startswith("W/") or len(value) < 2 or value[0] != '"' or value[-1] != '"':
        _fail("strong ETag")
    if any(ord(char) < 0x21 or ord(char) > 0x7e or char == '"' for char in value[1:-1]): _fail("strong ETag")
    return value


@dataclass(frozen=True)
class RangeSpec:
    start: int
    end: int
    total: int | None
    etag: str | None


def request_spec(offset, *, total=None, etag=None):
    """Construct the sole permitted initial or continuation byte range."""
    _integer(offset, "offset")
    if offset == 0:
        if total is not None or etag is not None: _fail("initial request state")
        return RangeSpec(0, 0, None, None)
    if total is None or etag is None: _fail("continuation needs total and ETag")
    _integer(total, "total")
    if not 1 <= total <= MAX_OBJECT_BYTES or not 1 <= offset < total: _fail("continuation range")
    return RangeSpec(offset, min(offset + CHUNK_BYTES - 1, total - 1), total, _etag(etag))


def _headers(headers):
    if hasattr(headers, "raw_items") and callable(headers.raw_items): pairs = list(headers.raw_items())
    elif hasattr(headers, "items") and callable(headers.items): pairs = list(headers.items())
    elif isinstance(headers, (list, tuple)): pairs = list(headers)
    else: _fail("headers")
    normalized = {}
    total = 0
    for pair in pairs:
        if not isinstance(pair, tuple) or len(pair) != 2: _fail("header item")
        name, value = pair
        if type(name) is not str or type(value) is not str or "\r" in name + value or "\n" in name + value:
            _fail("header text")
        try: size = len(name.encode("ascii")) + len(value.encode("ascii")) + 4
        except UnicodeEncodeError as error: raise ValueError("gas range protocol: header ASCII") from error
        total += size
        if total > 65536: _fail("header bytes")
        key = name.casefold()
        if key in _IDENTITY and key in normalized: _fail("duplicate identity/framing header")
        normalized[key] = value
    return normalized


def _decimal(value, name):
    if type(value) is not str or len(value) > 20 or _DECIMAL.fullmatch(value) is None: _fail(name)
    return int(value)


def validate_response(spec, *, status, url, headers):
    """Validate metadata for exactly one requested range, without its body."""
    if not isinstance(spec, RangeSpec): _fail("range spec")
    start, end = _integer(spec.start, "spec start"), _integer(spec.end, "spec end")
    if end < start: _fail("spec order")
    if spec.total is None:
        if start != 0 or end != 0 or spec.etag is not None: _fail("initial spec")
    else:
        _integer(spec.total, "spec total")
        if not 1 <= spec.total <= MAX_OBJECT_BYTES or not 1 <= start <= end < spec.total or end != min(start + CHUNK_BYTES - 1, spec.total - 1):
            _fail("continuation spec")
        _etag(spec.etag)
    if type(status) is not int or status != 206 or type(url) is not str or url != URL: _fail("response status or URL")
    values = _headers(headers)
    content_range = values.get("content-range")
    if type(content_range) is not str or len(content_range) > 128 or _RANGE.fullmatch(content_range) is None:
        _fail("Content-Range")
    match = _RANGE.fullmatch(content_range)
    assert match is not None
    response_start, response_end, total = (_decimal(value, "Content-Range decimal") for value in match.groups())
    if not 1 <= total <= MAX_OBJECT_BYTES or response_start != start or response_end != end or response_end < response_start:
        _fail("Content-Range identity")
    if spec.total is not None and total != spec.total: _fail("Content-Range total")
    etag = _etag(values.get("etag"))
    if spec.etag is not None and etag != spec.etag: _fail("ETag changed")
    encoding = values.get("content-encoding")
    if encoding is not None and encoding.casefold() != "identity": _fail("Content-Encoding")
    content_type = values.get("content-type")
    if content_type is not None and content_type.casefold().lstrip().startswith("multipart/"):
        _fail("multipart Content-Type")
    transfer = values.get("transfer-encoding")
    length = response_end - response_start + 1
    if transfer is not None and transfer.casefold() != "chunked": _fail("Transfer-Encoding")
    if transfer is not None and "content-length" in values: _fail("Content-Length with Transfer-Encoding")
    if "content-length" in values and _decimal(values["content-length"], "Content-Length") != length:
        _fail("Content-Length")
    return dict(total=total, etag=etag, start=response_start, end=response_end, length=length, headers=values)


__all__ = ["URL", "MAX_BYTES", "MAX_OBJECT_BYTES", "CHUNK_BYTES", "MAX_REQUESTS", "MIN_FREE", "WALL_SECONDS", "SOCKET_TIMEOUT", "RangeSpec", "request_spec", "validate_response"]
