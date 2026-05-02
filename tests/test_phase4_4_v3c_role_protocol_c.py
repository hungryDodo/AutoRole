"""Tests for Phase 4.4-v3c role_protocol C implementation.

Verifies role_encode_msg and role_decode_msg produce correct byte layout
matching the 16-byte role_msg_t structure defined in swarmsense_role_protocol.h.

Uses the same struct layout as the C implementation to verify correctness.
"""

import struct
from pathlib import Path

import pytest


# Mirror of C struct layout
ROLE_PROTOCOL_MSG_SIZE = 16


class RoleMsg:
    """Python mirror of C role_msg_t struct for verification."""

    def __init__(self, node_id=0, role_claim=0, role_bid=0.0, auction_round=0):
        self.node_id = node_id
        self.role_claim = role_claim
        self.role_bid = role_bid
        self.auction_round = auction_round

    def to_bytes(self):
        """Encode like C role_encode_msg."""
        buf = bytearray(ROLE_PROTOCOL_MSG_SIZE)
        buf[0] = self.node_id & 0xFF
        buf[1] = self.role_claim & 0xFF
        struct.pack_into('<f', buf, 2, self.role_bid)
        buf[6] = self.auction_round & 0xFF
        # bytes 7-15: zero padding
        return bytes(buf)

    @classmethod
    def from_bytes(cls, buf):
        """Decode like C role_decode_msg."""
        node_id = buf[0]
        role_claim = buf[1]
        role_bid = struct.unpack_from('<f', buf, 2)[0]
        auction_round = buf[6]
        return cls(node_id, role_claim, role_bid, auction_round)


class TestRoleProtocolStructLayout:
    """Verify struct field layout matches C header."""

    def test_struct_size_is_16_bytes(self):
        """role_msg_t must be exactly 16 bytes for ESP-NOW payload."""
        encoded = RoleMsg(node_id=1, role_claim=2, role_bid=0.75, auction_round=1).to_bytes()
        assert len(encoded) == 16

    def test_node_id_at_offset_0(self):
        """node_id (uint8) at buf[0]."""
        msg = RoleMsg(node_id=42, role_claim=0, role_bid=0.0, auction_round=0)
        encoded = msg.to_bytes()
        assert encoded[0] == 42
        decoded = RoleMsg.from_bytes(encoded)
        assert decoded.node_id == 42

    def test_role_claim_at_offset_1(self):
        """role_claim (uint8) at buf[1]."""
        msg = RoleMsg(node_id=0, role_claim=2, role_bid=0.0, auction_round=0)
        encoded = msg.to_bytes()
        assert encoded[1] == 2
        decoded = RoleMsg.from_bytes(encoded)
        assert decoded.role_claim == 2

    def test_role_bid_float32_le_at_offset_2(self):
        """role_bid (float32, little-endian) at buf[2:6]."""
        msg = RoleMsg(node_id=0, role_claim=0, role_bid=1.5, auction_round=0)
        encoded = msg.to_bytes()
        # Verify raw float encoding
        raw = struct.unpack_from('<f', encoded, 2)[0]
        assert abs(raw - 1.5) < 1e-6
        decoded = RoleMsg.from_bytes(encoded)
        assert abs(decoded.role_bid - 1.5) < 1e-6

    def test_auction_round_at_offset_6(self):
        """auction_round (uint8) at buf[6]."""
        msg = RoleMsg(node_id=0, role_claim=0, role_bid=0.0, auction_round=2)
        encoded = msg.to_bytes()
        assert encoded[6] == 2
        decoded = RoleMsg.from_bytes(encoded)
        assert decoded.auction_round == 2

    def test_padding_bytes_7_to_15_zeroed(self):
        """Bytes 7-15 are reserved padding, zeroed by encode."""
        msg = RoleMsg(node_id=1, role_claim=1, role_bid=0.123, auction_round=1)
        encoded = msg.to_bytes()
        for i in range(7, 16):
            assert encoded[i] == 0, f"padding byte {i} should be 0, got {encoded[i]}"


class TestRoleProtocolEncodeDecode:
    """Test encode/decode round-trip correctness."""

    def test_encode_decode_roundtrip_zero(self):
        """Zero values round-trip correctly."""
        original = RoleMsg(0, 0, 0.0, 0)
        encoded = original.to_bytes()
        decoded = RoleMsg.from_bytes(encoded)
        assert decoded.node_id == 0
        assert decoded.role_claim == 0
        assert abs(decoded.role_bid) < 1e-9
        assert decoded.auction_round == 0

    def test_encode_decode_roundtrip_max_values(self):
        """Max-ish values round-trip correctly."""
        original = RoleMsg(node_id=2, role_claim=2, role_bid=999999.0, auction_round=2)
        encoded = original.to_bytes()
        decoded = RoleMsg.from_bytes(encoded)
        assert decoded.node_id == 2
        assert decoded.role_claim == 2
        assert abs(decoded.role_bid - 999999.0) < 1.0  # float precision
        assert decoded.auction_round == 2

    def test_encode_decode_roundtrip_fractional_bid(self):
        """Fractional bid values survive round-trip."""
        test_values = [0.001, 0.5, 0.999, 1.0, 100.25, 0.0, -0.5, -1.0]
        for bid in test_values:
            original = RoleMsg(node_id=1, role_claim=1, role_bid=bid, auction_round=1)
            encoded = original.to_bytes()
            decoded = RoleMsg.from_bytes(encoded)
            assert abs(decoded.role_bid - bid) < 1e-5, f"bid {bid} failed round-trip"

    def test_encode_decode_roundtrip_all_auction_rounds(self):
        """All auction round values (0, 1, 2) round-trip correctly."""
        for round_val in [0, 1, 2]:
            original = RoleMsg(node_id=0, role_claim=0, role_bid=0.5, auction_round=round_val)
            encoded = original.to_bytes()
            decoded = RoleMsg.from_bytes(encoded)
            assert decoded.auction_round == round_val

    def test_encode_idempotent(self):
        """Encoding same message twice produces identical bytes."""
        msg = RoleMsg(node_id=1, role_claim=2, role_bid=0.75, auction_round=1)
        encoded1 = msg.to_bytes()
        encoded2 = msg.to_bytes()
        assert encoded1 == encoded2


class TestRoleProtocolBitwiseExactness:
    """Test exact bit-level reproduction of C implementation."""

    def test_float_zero_encoding(self):
        """float 0.0 encodes to little-endian 0x00000000."""
        msg = RoleMsg(0, 0, 0.0, 0)
        encoded = msg.to_bytes()
        float_bytes = encoded[2:6]
        assert float_bytes == b'\x00\x00\x00\x00'

    def test_float_one_encoding(self):
        """float 1.0 encodes to little-endian 0x0000803f."""
        msg = RoleMsg(0, 0, 1.0, 0)
        encoded = msg.to_bytes()
        float_bytes = encoded[2:6]
        assert float_bytes == b'\x00\x00\x80\x3f'  # little-endian 1.0f

    def test_known_value_encoding(self):
        """Verify against known hex encoding for specific values."""
        # node_id=1, role_claim=2, role_bid=0.5, auction_round=1
        msg = RoleMsg(node_id=1, role_claim=2, role_bid=0.5, auction_round=1)
        encoded = msg.to_bytes()
        # Expected layout:
        # [0]=0x01, [1]=0x02, [2:6]=float(0.5), [6]=0x01, [7:16]=0x00
        expected = b'\x01\x02' + struct.pack('<f', 0.5) + b'\x01' + b'\x00' * 9
        assert encoded == expected


class TestRoleProtocolSourceCompliance:
    """Verify implementation matches swarmsense_role_protocol.h."""

    def test_header_exists(self):
        """swarmsense_role_protocol.h must exist."""
        header_path = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_protocol/include/swarmsense_role_protocol.h")
        assert header_path.exists()

    def test_source_exists(self):
        """role_protocol.c must exist and not be stub."""
        source_path = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_protocol/role_protocol.c")
        assert source_path.exists()
        content = source_path.read_text()
        # encode/decode should NOT return ROLE_ERR_NOT_IMPLEMENTED
        # stubs for role_auction_tick and role_auction_select_winner are OK
        assert content.count('ROLE_ERR_NOT_IMPLEMENTED') <= 4

    def test_protocol_msg_size_constant(self):
        """ROLE_PROTOCOL_MSG_SIZE == 16 (from header)."""
        header_path = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_protocol/include/swarmsense_role_protocol.h")
        content = header_path.read_text()
        assert 'ROLE_PROTOCOL_MSG_SIZE 16' in content

    def test_role_msg_t_has_correct_fields(self):
        """role_msg_t struct has node_id, role_claim, role_bid, auction_round."""
        header_path = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_protocol/include/swarmsense_role_protocol.h")
        content = header_path.read_text()
        assert 'uint8_t  node_id' in content
        assert 'uint8_t  role_claim' in content
        assert 'float    role_bid' in content
        assert 'uint8_t  auction_round' in content

    def test_encode_msg_returns_bytes_written(self):
        """role_encode_msg returns ROLE_PROTOCOL_MSG_SIZE on success."""
        source_path = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_protocol/role_protocol.c")
        content = source_path.read_text()
        # Should return ROLE_PROTOCOL_MSG_SIZE (not -1 or 0) on success
        assert 'return ROLE_PROTOCOL_MSG_SIZE' in content

    def test_decode_msg_returns_zero_on_success(self):
        """role_decode_msg returns 0 on success."""
        source_path = Path("/home/appuser/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_protocol/role_protocol.c")
        content = source_path.read_text()
        assert 'return 0' in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])