"""Sourcefree permission, resource and transport boundaries; no network."""
import hashlib
from http.client import IncompleteRead
from io import BytesIO
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
import urllib.error
import urllib.request
import zipfile

import pytest

from scripts.data import acquire_gas_full_archive as instrument


AUTH = {"source": "explicit_owner_reply", "scope": "uci251_full_archive_8GiB_7200s",
        "quoted_reply": "synthetic test authorization only"}


class Reply(BytesIO):
    status = 200
    url = instrument.URL

    def __init__(self, body, headers=None):
        super().__init__(body)
        self.headers = headers or {}
        self.read_calls = 0

    def read(self, amount=-1):
        self.read_calls += 1
        return super().read(amount)


def disk(_):
    return SimpleNamespace(free=instrument.MIN_FREE)


def test_missing_authorization_or_disk_space_cannot_open_network(tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("network was opened")
    with pytest.raises(ValueError, match="authorization"):
        instrument.acquire(tmp_path / "new.zip", {}, opener=forbidden, disk_usage=disk)
    with pytest.raises(ValueError, match="9 GiB"):
        instrument.acquire(tmp_path / "new.zip", AUTH, opener=forbidden,
                           disk_usage=lambda _: SimpleNamespace(free=1))


def test_oversized_headers_rejected_before_any_body_read(tmp_path):
    reply = Reply(b"never read", {"Content-Length": str(instrument.CAP + 1)})
    result = instrument.acquire(tmp_path / "new.zip", AUTH,
                                opener=lambda *a, **k: reply, disk_usage=disk)
    assert not result["complete"] and reply.read_calls == 0
    assert not (tmp_path / "new.zip").exists()


def test_valid_archive_catalogue_does_not_open_member_bodies(tmp_path, monkeypatch):
    memory = BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        archive.writestr("reserved_confirmation", b"must remain unread")
    body = memory.getvalue()
    def forbidden(*args, **kwargs):
        raise AssertionError("a reserved member was opened")
    monkeypatch.setattr(zipfile.ZipFile, "open", forbidden)
    result = instrument.acquire(tmp_path / "new.zip", AUTH,
                                opener=lambda *a, **k: Reply(body), disk_usage=disk)
    assert result["complete"] and result["member_bodies_opened"] == 0
    assert result["received_bytes"] == len(body)
    assert result["sha256"] == hashlib.sha256(body).hexdigest()
    assert (tmp_path / "new.zip").stat().st_mode & 0o777 == 0o600


def test_invalid_response_bytes_and_partial_byte_cap_are_retained(tmp_path, monkeypatch):
    result = instrument.acquire(tmp_path / "invalid.zip", AUTH,
                                opener=lambda *a, **k: Reply(b"not a ZIP"), disk_usage=disk)
    assert not result["complete"] and result["received_bytes"] == 9
    assert (tmp_path / "invalid.zip").read_bytes() == b"not a ZIP"
    monkeypatch.setattr(instrument, "CAP", 8)
    result = instrument.acquire(tmp_path / "partial.zip", AUTH,
                                opener=lambda *a, **k: Reply(b"PK\x03\x04" + b"x" * 40), disk_usage=disk)
    assert not result["complete"] and result["received_bytes"] == 8
    assert (tmp_path / "partial.zip").stat().st_size == 8


def test_redirect_is_terminal_without_following_target():
    paths = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/target")
            self.end_headers()
        def log_message(self, *args):
            pass
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(urllib.error.HTTPError) as captured:
                instrument.canonical_open(urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/redirect"), timeout=1)
            assert captured.value.code == 302
            captured.value.close()
            assert paths == ["/redirect"]
        finally:
            server.shutdown()
            thread.join()


def test_whole_operation_deadline_interrupts_a_stalled_opener(tmp_path, monkeypatch):
    monkeypatch.setattr(instrument, "WALL_SECONDS", .03)
    def slow(*args, **kwargs):
        time.sleep(.5)
        raise AssertionError("deadline did not interrupt")
    result = instrument.acquire(tmp_path / "never.zip", AUTH, opener=slow, disk_usage=disk)
    assert not result["complete"] and "whole-operation" in result["failure"]
    assert result["received_bytes"] == 0


def test_incomplete_read_partial_has_separate_received_and_retained_evidence(tmp_path):
    class Partial(Reply):
        def read(self, amount=-1):
            raise IncompleteRead(b"PK\x03\x04", 100)
    result = instrument.acquire(tmp_path / "partial.zip", AUTH,
                                opener=lambda *a, **k: Partial(b""), disk_usage=disk)
    assert not result["complete"] and "IncompleteRead" in result["failure"]
    assert result["received_bytes"] == result["retained_bytes"] == 4
    assert result["sha256"] == hashlib.sha256(b"PK\x03\x04").hexdigest()


def test_known_content_length_at_exact_cap_is_valid(tmp_path, monkeypatch):
    memory = BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        archive.writestr("metadata_only", b"secret")
    body = memory.getvalue()
    monkeypatch.setattr(instrument, "CAP", len(body))
    result = instrument.acquire(tmp_path / "exact.zip", AUTH,
                                opener=lambda *a, **k: Reply(body, {"Content-Length": str(len(body))}),
                                disk_usage=disk)
    assert result["complete"] and result["received_bytes"] == len(body)


def test_longer_socket_wait_is_bounded_and_forwarded_without_new_retry(tmp_path):
    seen = []
    def capture(request, timeout):
        seen.append(timeout)
        return Reply(b"not ZIP")
    result = instrument.acquire(tmp_path / "one.zip", AUTH, opener=capture, disk_usage=disk,
                                socket_timeout_seconds=120)
    assert seen == [120] and not result["complete"] and result["attempts"] == 1
    for value in (0, 301, float("inf"), True):
        with pytest.raises(ValueError, match="timeout"):
            instrument.acquire(tmp_path / "never.zip", AUTH, opener=capture, disk_usage=disk,
                               socket_timeout_seconds=value)
    assert seen == [120]


def test_recovery_requires_a_new_owner_reply_before_partial_file_access(tmp_path):
    from scripts.data.recover_gas_full_archive import validate_recovery_authorization
    with pytest.raises(ValueError, match="new explicit"):
        validate_recovery_authorization(AUTH, {}, tmp_path / "not_opened")
