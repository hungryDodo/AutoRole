"""Selected ZIP-member facade for causal generated flat-row qualification.

ZIP buffering may decompress ahead of logical row use.  This wrapper reports
only the logical rows consumed by ``ValidatedFlatGasBins`` and makes no
physical-I/O or native-admission claim.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
import zipfile

from .gas_catalogue import MAX_MEMBER_BYTES, require_value_access
from .gas_flat_rows import ValidatedFlatGasBins


def _fail(message):
    raise ValueError("selected gas member: " + message)


class SelectedGasMemberBins:
    """Context-managed selected-member rows with explicit completion."""

    def __init__(self, archive_path, selection, name, *, expected_width, expected_sha256):
        if type(expected_width) is not int or expected_width not in (91, 92):
            _fail("explicit candidate width91 or92 required")
        if type(expected_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
            _fail("expected SHA256 must be lowercase hex")
        if type(name) is not str or not name: _fail("selected name differs")
        # This validates selection self-consistency only; it is not source
        # provenance or an authorization to touch a confirmation member.
        row = require_value_access(selection, name)
        selected = selection.get("selected") if isinstance(selection, dict) else None
        if not isinstance(selected, dict): _fail("selection differs")
        matches = [item for split in ("FIT", "DEVELOPMENT", "CONFIRMATION")
                   for item in selected.get(split, []) if isinstance(item, dict) and item.get("name") == name]
        if len(matches) != 1: _fail("selected name must occur exactly once across all splits")
        if any(type(row.get(key)) is not int for key in ("compressed_size", "uncompressed_size", "crc32")):
            _fail("selected member identity types differ")
        if row["compressed_size"] < 0 or not 1 <= row["uncompressed_size"] <= MAX_MEMBER_BYTES or not 0 <= row["crc32"] <= 0xffffffff:
            _fail("selected member identity bounds differ")
        snapshot = deepcopy(row)
        digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if selection.get("selection_sha256") != digest: _fail("selection digest differs")
        self._archive_path = archive_path
        self._name = name
        self._width = expected_width
        self._sha256 = expected_sha256
        self._row = snapshot
        self._selection_digest = digest
        self._archive = self._member = self._flat = None
        self._zip_identity = None
        self._entered = self._closed = self._finished = False
        self._terminal_error = None

    def __enter__(self):
        if self._entered or self._closed: _fail("context may be entered once")
        self._entered = True
        try:
            archive = zipfile.ZipFile(self._archive_path, "r")
            self._archive = archive
            infos = [info for info in archive.infolist() if info.filename == self._name]
            if len(infos) != 1: _fail("selected ZIP member is missing or duplicated")
            info = infos[0]
            if info.filename != self._name or info.orig_filename != self._name:
                _fail("selected ZIP original name differs")
            # Support only standard descriptor/UTF8 flags and DEFLATE options;
            # reject encryption, patched data, masked headers and reserved bits.
            allowed_flags = 0x0808 | (0x0006 if info.compress_type == zipfile.ZIP_DEFLATED else 0)
            self._zip_identity = dict(filename=info.filename, original_filename=info.orig_filename,
                                      compression_method=info.compress_type, flag_bits=info.flag_bits,
                                      compressed_size=info.compress_size, uncompressed_size=info.file_size,
                                      crc32=info.CRC)
            if info.is_dir() or info.flag_bits & ~allowed_flags or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                _fail("selected ZIP member type is unsupported")
            identity = (self._row["compressed_size"], self._row["uncompressed_size"], self._row["crc32"])
            if (info.compress_size, info.file_size, info.CRC) != identity:
                _fail("selected ZIP member identity differs")
            member = archive.open(info, "r")
            self._member = member
            self._flat = ValidatedFlatGasBins(self._lines(), expected_width=self._width,
                                               expected_identity=dict(byte_length=info.file_size, crc32=info.CRC,
                                                                      sha256=self._sha256))
            return self
        except Exception as error:
            self._terminal_error = type(error).__name__ + ": " + str(error)
            self._close()
            raise

    def __exit__(self, *error):
        self._close()

    def __iter__(self):
        return self

    def __next__(self):
        self._require_open()
        try:
            return next(self._flat)
        except StopIteration:
            # Actor exhaustion is not a terminal source failure: a retained
            # boundary/tail may still need explicit completion.
            raise
        except Exception as error:
            self._terminal(error)

    def finish_member_admission(self):
        self._require_open()
        if self._finished: return self.record()
        try:
            self._flat.finish_member_admission()
            # ``ValidatedFlatGasBins`` has drained its line generator.  A
            # final read forces ZipExtFile's EOF/CRC path without claiming
            # anything about decompressor prefetch or physical byte traffic.
            if self._member.read(1) != b"": _fail("member has unread bytes after flat EOF")
            self._finished = True
            return self.record()
        except Exception as error:
            self._terminal(error)

    def _lines(self):
        while True:
            line = self._member.readline(8193)
            if not line: return
            if type(line) is not bytes or len(line) > 8192:
                _fail("member line exceeds bounded ASCII row contract")
            yield line

    def _require_open(self):
        if not self._entered: _fail("context has not been entered")
        if self._closed: _fail("context is closed")

    def _terminal(self, error):
        self._terminal_error = type(error).__name__ + ": " + str(error)
        self._close()
        raise error

    def _close(self):
        if self._closed: return
        self._closed = True
        try:
            if self._member is not None:
                self._member.close()
        finally:
            if self._archive is not None:
                self._archive.close()

    def record(self):
        flat = None if self._flat is None else self._flat.record()
        return dict(schema="autorole.gas-selected-member-bins.v1", entered=self._entered,
                    closed=self._closed, error=self._terminal_error,
                    selection_sha256=self._selection_digest, selected_member=deepcopy(self._row),
                    zip_member_metadata=deepcopy(self._zip_identity),
                    source=flat, member_rows_and_identity_complete=self._finished,
                    native_admission=False, new_deployment_costs_admitted=False,
                    source_buffer_peak_complete=False, physical_clock_bound_verified=False)


__all__ = ["SelectedGasMemberBins"]
