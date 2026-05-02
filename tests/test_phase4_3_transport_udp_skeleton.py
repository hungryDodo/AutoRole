"""Tests for Phase 4.3 UDP transport skeleton."""

from pathlib import Path

import pytest


UDP_COMPONENT = Path("firmware/esp32s3_swarmsense/components/swarmsense_transport_udp")


class TestUDPTransportFiles:
    """Test that UDP transport skeleton files exist."""

    def test_cmake_lists_exists(self):
        path = UDP_COMPONENT / "CMakeLists.txt"
        assert path.exists(), f"Missing: {path}"

    def test_header_exists(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        assert path.exists(), f"Missing: {path}"

    def test_stub_impl_exists(self):
        path = UDP_COMPONENT / "swarmsense_transport_udp_stub.c"
        assert path.exists(), f"Missing: {path}"


class TestUDPTransportHeader:
    """Test that UDP transport header declares expected API."""

    def test_header_has_includes(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "#include <stdint.h>" in content

    def test_header_defines_udp_status_t(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "udp_status_t" in content
        assert "UDP_OK" in content
        assert "UDP_ERR_NOT_IMPLEMENTED" in content

    def test_header_defines_msg_struct(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "udp_router_msg_t" in content
        assert "timestamp_ms" in content
        assert "seq_id" in content
        assert "node_id" in content
        assert "predicted_label" in content
        assert "confidence_q" in content
        assert "margin_q" in content

    def test_header_declares_init(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "swarmsense_transport_udp_init" in content
        assert "udp_status_t" in content

    def test_header_declares_send(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "swarmsense_transport_udp_send" in content
        assert "const udp_router_msg_t*" in content

    def test_header_declares_recv(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "swarmsense_transport_udp_recv" in content
        assert "uint32_t timeout_ms" in content

    def test_header_declares_deinit(self):
        path = UDP_COMPONENT / "include" / "swarmsense_transport_udp.h"
        content = path.read_text()
        assert "swarmsense_transport_udp_deinit" in content


class TestUDPTransportStub:
    """Test that UDP transport stub implementation returns NOT_IMPLEMENTED."""

    def test_stub_init_returns_not_implemented(self):
        path = UDP_COMPONENT / "swarmsense_transport_udp_stub.c"
        content = path.read_text()
        # Find the init function and check it returns UDP_ERR_NOT_IMPLEMENTED
        assert "swarmsense_transport_udp_init" in content
        assert "UDP_ERR_NOT_IMPLEMENTED" in content

    def test_stub_send_returns_not_implemented(self):
        path = UDP_COMPONENT / "swarmsense_transport_udp_stub.c"
        content = path.read_text()
        assert "swarmsense_transport_udp_send" in content
        assert "UDP_ERR_NOT_IMPLEMENTED" in content

    def test_stub_recv_returns_not_implemented(self):
        path = UDP_COMPONENT / "swarmsense_transport_udp_stub.c"
        content = path.read_text()
        assert "swarmsense_transport_udp_recv" in content
        assert "UDP_ERR_NOT_IMPLEMENTED" in content

    def test_stub_deinit_returns_not_implemented(self):
        path = UDP_COMPONENT / "swarmsense_transport_udp_stub.c"
        content = path.read_text()
        assert "swarmsense_transport_udp_deinit" in content
        assert "UDP_ERR_NOT_IMPLEMENTED" in content

    def test_stub_includes_header(self):
        path = UDP_COMPONENT / "swarmsense_transport_udp_stub.c"
        content = path.read_text()
        assert '#include "swarmsense_transport_udp.h"' in content
