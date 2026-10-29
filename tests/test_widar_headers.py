"""Source-free differential and malformed-input checks for header qualification."""
import io
import struct
import zipfile
import zlib

import pytest

from autorole.data import widar_headers as w


def frame(timestamp=0xfedcba98, counter=65535):
    # Literal offsets from linked reader C, including reserved bytes6..7.
    n = 192
    meta = (timestamp.to_bytes(4, "little") + counter.to_bytes(2, "little") + b"RS" +
            bytes([3, 1, 201, 202, 203, 164, 31, 0x24]) + n.to_bytes(2, "little") + b"\x34\x12")
    body = meta + bytes(n)
    return (len(body) + 1).to_bytes(2, "big") + b"\xbb" + body


def test_literal_reader_layout_and_total_record_cut():
    one = frame()
    unknown = b"\0\x02\x01\xff"
    result = w.parse_frames(unknown + one * 64 + b"\0")
    assert result["complete_records"] == 64
    assert result["consumed_bytes"] == 4 + 63 * len(one)
    row = result["records"][1]
    assert (row["timestamp_low"], row["bfee_count"], row["Nrx"], row["Ntx"]) == (0xfedcba98, 65535, 3, 1)
    assert (row["noise"], row["rssi_a"], row["rate_n_flags"]) == (-92, 201, 0x1234)
    assert w.parse_frames(one + one[:-1])["complete_records"] == 1


@pytest.mark.parametrize("bad", [b"\0\0\xbb", b"\x10\x01\xbb", b"\0\x02\xbbx"])
def test_bad_frame_lengths_are_rejected(bad):
    with pytest.raises(ValueError):
        w.parse_frames(bad)


def test_bad_dimensions_and_encoded_length():
    raw = bytearray(frame())
    raw[11] = 4  # body byte8=Nrx, after2byte length+code
    with pytest.raises(ValueError, match="dimension"):
        w.parse_frames(raw)
    raw = bytearray(frame())
    raw[19] = 0  # body byte16=len low
    with pytest.raises(ValueError, match="byte count"):
        w.parse_frames(raw)


def test_bounded_deflate_prefix_and_stored():
    original = b"a" * (1 << 20)
    obj = zlib.compressobj(wbits=-15)
    compressed = obj.compress(original) + obj.flush()
    output, report = w.decompress_prefix(compressed, 8, 123)
    assert output == original[:123] and report["prefix_capped"] and not report["full_member_CRC_verified"]
    assert w.decompress_prefix(b"abcdef", 0, 3)[0] == b"abc"


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_zipfile_differential_directory_and_member(method):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", method) as z:
        z.comment = b"ordinary archive comment"
        z.writestr("20181109/user1/member.dat", frame() * 2)
        z.writestr("folder/", b"")
    raw = stream.getvalue()
    locator = w.find_eocd(raw, 0, len(raw))
    entries = w.parse_directory(raw[locator["offset"]:locator["offset"] + locator["size"]], locator, len(raw))
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        info = z.getinfo("20181109/user1/member.dat")
        entry = entries[0]
        assert (entry["crc32"], entry["compressed_size"]) == (info.CRC, info.compress_size)
        offset = entry["local_offset"]
        length = w.local_header_length(raw[offset:offset + 30])
        assert w.validate_local(raw[offset:offset + length], entry) == length
        data = raw[offset + length:offset + length + entry["compressed_size"]]
        assert w.decompress_prefix(data, method, 131072)[0] == z.read(info)


def central64(local=2**32 + 70, uncompressed=999, compressed=25):
    name = b"member"
    extra = struct.pack("<HHQQQ", 1, 24, uncompressed, compressed, local)
    fixed = struct.pack("<4s6H3L5H2L", b"PK\x01\x02", 45, 45, 0, 8, 0, 0,
                        7, 0xffffffff, 0xffffffff, len(name), len(extra), 0, 0, 0, 0, 0xffffffff)
    return fixed + name + extra


def test_eocd_false_signature_in_comment_is_not_selected():
    comment = b"comment with false PK\x05\x06 marker"
    end = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 1, 1, 10, 0, len(comment))
    raw = b"x" * 10 + end + comment
    assert w.find_eocd(raw, 0, len(raw))["eocd_offset"] == 10


def test_zip64_logical_offsets_and_extra_order_without_large_allocation():
    directory = central64()
    offset = 2**32 + 10000
    record_offset = offset + len(directory)
    record = struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, 1, 1, len(directory), offset)
    locator_bytes = struct.pack("<4sLQL", b"PK\x06\x07", 0, record_offset, 1)
    end = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xffff, 0xffff, 0xffffffff, 0xffffffff, 0)
    tail = record + locator_bytes + end
    total = record_offset + len(tail)
    locator = w.find_eocd(tail, record_offset, total)
    resolved = w.resolve_zip64(record, record_offset, locator)
    rows = w.parse_directory(directory, resolved, total)
    assert (rows[0]["uncompressed_size"], rows[0]["compressed_size"], rows[0]["local_offset"]) == (999, 25, 2**32 + 70)
    with pytest.raises(ValueError, match="identity"):
        w.resolve_zip64(record, record_offset + 1, locator)


def test_descriptor_placeholders_and_contradictions():
    name = b"x"
    entry = dict(name="x", flags=8, method=8, crc32=123, compressed_size=10, uncompressed_size=20)
    fixed = struct.pack("<4s5H3L2H", b"PK\x03\x04", 20, 8, 8, 0, 0, 0, 0, 0, 1, 0)
    assert w.validate_local(fixed + name, entry) == 31
    bad = bytearray(fixed + name)
    bad[14:18] = (42).to_bytes(4, "little")
    with pytest.raises(ValueError, match="differs"):
        w.validate_local(bad, entry)


def test_central_bounds_overlap_and_path_rejected():
    directory = central64(local=2**32 + 9999)
    offset = 2**32 + 10000
    locator = dict(entries=1, size=len(directory), offset=offset, eocd_offset=offset + len(directory), zip64=False)
    with pytest.raises(ValueError, match="crosses"):
        w.parse_directory(directory, locator, locator["eocd_offset"] + 22)
    with pytest.raises(ValueError, match="path"):
        w._name(b"../member", 0)


def test_actual_local_extra_bytes_are_in_selected_span():
    entry = dict(local_offset=100, compressed_size=100)
    assert w.selected_payload_start(entry, 30, 300) == 130
    with pytest.raises(ValueError, match="actual local boundary"):
        w.selected_payload_start(entry, 150, 300)


def test_independent_literal_replay_matches_synthetic_frames():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
    from replay_widar_headers import replay_prefix
    raw = b"\0\x02\x01\xff" + frame() * 64 + frame()[:-1]
    assert replay_prefix(raw) == w.parse_frames(raw)


def test_http_identity_rejects_before_body_and_retains_failure(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
    import audit_widar_headers as driver
    monkeypatch.setattr(driver, "BASE", tmp_path)
    class Response:
        status = 200
        headers = {"Content-Range": "bytes 0-2/10", "Content-Length": "3", "ETag": '"stable"'}
        reads = 0
        def __enter__(self):return self
        def __exit__(self, *unused):return False
        def read(self, count):self.reads += 1;return b"abc"[:count]
    response = Response()
    archive = dict(size_bytes=10, identity_header="etag", identity_value='"stable"')
    with pytest.raises(RuntimeError, match="range identity before body"):
        driver.fetch("wrong_status", "https://cloud.tsinghua.edu.cn/public.zip", span=(0, 2), archive=archive,
                     opener=lambda *a, **k: response)
    assert response.reads == 0 and (tmp_path / "http/wrong_status/result.json").exists()
    response.status = 206
    response.headers["ETag"] = '"changed"'
    with pytest.raises(RuntimeError, match="archive identity changed before body"):
        driver.fetch("wrong_ETag", "https://cloud.tsinghua.edu.cn/public.zip", span=(0, 2), archive=archive,
                     opener=lambda *a, **k: response)
    assert response.reads == 0
    response.headers["ETag"] = '"stable"'
    report, body = driver.fetch("valid", "https://cloud.tsinghua.edu.cn/public.zip", span=(0, 2), archive=archive,
                                opener=lambda *a, **k: response)
    assert body == b"abc" and response.reads == 1 and report["body_bytes"] == 3
    with pytest.raises(ValueError, match="network request cap"):
        driver.fetch("capped", "https://cloud.tsinghua.edu.cn/public.zip", span=(0, 2), archive=archive,
                     opener=lambda *a, **k: response, max_requests=3)
    with pytest.raises(ValueError, match="response byte cap"):
        driver.fetch("bytes_capped", "https://cloud.tsinghua.edu.cn/public.zip", span=(0, 2), archive=archive,
                     opener=lambda *a, **k: response, total_cap=3)
    assert response.reads == 1


def test_direct_download_link_never_reads_unexpected_200_body(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
    import audit_widar_direct_headers as direct
    monkeypatch.setattr(direct, "BASE", tmp_path)
    monkeypatch.setattr(direct.common, "BASE", tmp_path)
    folder = tmp_path / "metadata"
    folder.mkdir()
    (folder / "result.json").write_text(json.dumps({"selected": {"r1": {
        "file_path": "/CSI/20181109/user1/user1-1-1-1-1-r1.dat", "size": None}}}))
    class Response:
        reads = 0
        def close(self):pass
        def read(self, count):self.reads += 1;return b"unrequested sample bytes"
    response = Response()
    monkeypatch.setattr(direct.common.urllib.request, "build_opener",
                        lambda *unused: SimpleNamespace(open=lambda *a, **k: response))
    with pytest.raises(ValueError, match="redirect mismatch"):
        direct.identity("r1")
    assert response.reads == 0
