"""Sparse, read-only stdlib ZIP verification for retained Widar source envelopes."""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import PurePosixPath


def require(value, message):
    if not value:
        raise ValueError(message)


class RetainedArchive(io.IOBase):
    """Seekable virtual archive that refuses reads outside explicitly retained spans."""
    def __init__(self, total_bytes, segments):
        super().__init__()
        require(isinstance(total_bytes, int) and total_bytes > 0, "archive length")
        raw = []
        iterable = segments.items() if isinstance(segments, dict) else segments
        for item in iterable:
            start, value = item
            require(isinstance(start, int) and isinstance(value, (bytes, bytearray)) and value, "retained span")
            require(0 <= start and start + len(value) <= total_bytes, "retained span bounds")
            raw.append((start, bytes(value)))
        require(raw, "retained spans")
        raw.sort(key=lambda item: item[0]); merged = []
        for start, value in raw:
            if not merged or start > merged[-1][0] + len(merged[-1][1]):
                merged.append([start, value]); continue
            previous_start, previous = merged[-1]
            shared=min(previous_start+len(previous)-start,len(value))
            require(previous[start-previous_start:start-previous_start+shared]==value[:shared],"overlapping retained span mismatch")
            merged[-1][1] = previous + value[shared:]
        self.total_bytes = total_bytes; self._spans = tuple((start, bytes(value)) for start, value in merged); self._position = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self._position
    def _span(self, start, end):
        for offset, value in self._spans:
            if offset <= start and end <= offset + len(value): return value[start - offset:end - offset]
        raise ValueError("unretained archive range")
    def read(self, size=-1):
        require(isinstance(size, int), "read size")
        end = self.total_bytes if size < 0 else min(self.total_bytes, self._position + size)
        if end == self._position:
            return b""
        value = self._span(self._position, end); self._position = end
        return value
    def seek(self, offset, whence=io.SEEK_SET):
        require(whence in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END), "seek origin")
        base = 0 if whence == io.SEEK_SET else self._position if whence == io.SEEK_CUR else self.total_bytes
        position = base + offset; require(0 <= position <= self.total_bytes, "seek bounds"); self._position = position; return position


def _entry_metadata(entry):
    return dict(name=entry['name'], flags=int(entry['flags']), method=int(entry['method']), crc32=int(entry['crc32']),
                compressed_size=int(entry['compressed_size']), uncompressed_size=int(entry['uncompressed_size']), local_offset=int(entry['local_offset']))


def _zip_metadata(info):
    return dict(name=info.filename, flags=int(info.flag_bits), method=int(info.compress_type), crc32=int(info.CRC),
                compressed_size=int(info.compress_size), uncompressed_size=int(info.file_size), local_offset=int(info.header_offset))


def verify_archive(total_bytes, segments, entries, selected_raw):
    """Verify sparse archive metadata and an allowlisted set of text members using zipfile."""
    require(isinstance(entries, list) and entries and isinstance(selected_raw, dict), "source contract")
    expected = [_entry_metadata(entry) for entry in entries]
    require(len({row['name'] for row in expected}) == len(expected), "unique retained names")
    allow = set(selected_raw); require(0<len(allow)<=6 and allow <= {row['name'] for row in expected}, "selected source names allowlisted")
    for name, raw in selected_raw.items():
        require(isinstance(name, str) and isinstance(raw, (bytes, bytearray)) and 0<len(raw)<=524288, "selected text cap")
        path=PurePosixPath(name)
        require(not path.is_absolute() and '\\' not in name and ':' not in name and not any(p.startswith('.') or p.lower()=='__macosx' for p in path.parts),"safe selected source path")
        family=not path.suffix and any(path.name.lower()==p or path.name.lower().startswith((p+'-',p+'_')) for p in ('readme','license','copying'))
        require(path.suffix.lower() in ('.m','.c','.h','.py','.txt','.md') or family,'selected source text type')
    archive = RetainedArchive(total_bytes, segments)
    with zipfile.ZipFile(archive, 'r') as source:
        infos = source.infolist(); actual = [_zip_metadata(info) for info in infos]
        require(actual == expected, "stdlib central directory metadata")
        selected = {}
        for name in sorted(allow):
            info = source.getinfo(name); require(info.is_dir() is False and info.file_size <= 524288, "selected text identity/cap")
            with source.open(info, 'r') as member:
                value = member.read(524289)
                require(member.read(1) == b'', "selected text exceeds cap")
            require(value == bytes(selected_raw[name]), "selected source bytes")
            selected[name] = dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest(), crc32=int(info.CRC))
    return dict(flags=dict(stdlib_zipfile_metadata_exact=True, selected_text_crc_and_bytes_exact=True,
                           no_unretained_archive_bytes_exposed=True, no_CSI_member_opened=True),
                archive_bytes=total_bytes, central_directory_entries=len(expected), selected_text=selected,
                retained_segments=len(archive._spans), retained_bytes=sum(len(value) for _, value in archive._spans))
