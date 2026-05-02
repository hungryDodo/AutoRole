"""Role-aware gossip messages for the CW-Gossip-Role protocol.

This module extends the base gossip message schema with role-specific
fields for distributed role auction among swarm nodes.

Role Auction Protocol:
    Round 0: Nodes broadcast role claims + bid (confidence/quality metric)
    Round 1: Nodes submit updated bids based on competitors
    Round 2: Deterministic winner selection

Designed for ESP-NOW 250-byte payload constraint.
"""
from __future__ import annotations
from dataclasses import dataclass
import struct


# ESP-NOW payload limit
ESP_NOW_PAYLOAD_SIZE = 250

# Role protocol message size (16 bytes as specified)
ROLE_PROTOCOL_MSG_SIZE = 16


@dataclass
class RoleMessage:
    """Role-aware message for distributed role auction.

    Extends the base gossip message schema with role-specific fields
    for two-round auction protocol.

    Attributes:
        node_id: Specialist node identifier (0-2)
        role_claim: Role this node is offering (e.g., 0=WRIST, 1=CHEST, 2=ANKLE)
        role_bid: Confidence/quality metric for auction (higher = better)
        auction_round: Current auction round (0, 1, or 2)
    """
    node_id: int
    role_claim: int
    role_bid: float
    auction_round: int  # 0, 1, or 2

    def __post_init__(self):
        if not 0 <= self.node_id <= 255:
            raise ValueError(f"node_id must be 0-255, got {self.node_id}")
        if not 0 <= self.role_claim <= 255:
            raise ValueError(f"role_claim must be 0-255, got {self.role_claim}")
        if not 0 <= self.auction_round <= 2:
            raise ValueError(f"auction_round must be 0, 1, or 2, got {self.auction_round}")

    def to_bytes(self) -> bytes:
        """Serialize RoleMessage to bytes for ESP-NOW transmission.

        Format (16 bytes):
        - uint8: node_id
        - uint8: role_claim
        - float32: role_bid (little-endian)
        - uint8: auction_round
        - padding: 11 bytes (for future extensions / alignment)

        Returns:
            16-byte serialized message
        """
        buf = bytearray(ROLE_PROTOCOL_MSG_SIZE)
        buf[0] = self.node_id & 0xFF
        buf[1] = self.role_claim & 0xFF
        # Pack float32 in little-endian
        struct.pack_into('<f', buf, 2, self.role_bid)
        buf[6] = self.auction_round & 0xFF
        # bytes 7-15 are padding
        return bytes(buf)

    @classmethod
    def from_bytes(cls, data: bytes) -> RoleMessage:
        """Deserialize RoleMessage from bytes.

        Args:
            data: 16-byte serialized message

        Returns:
            RoleMessage instance

        Raises:
            ValueError: If data is not exactly 16 bytes
        """
        if len(data) < ROLE_PROTOCOL_MSG_SIZE:
            raise ValueError(
                f"Data too short: got {len(data)} bytes, need {ROLE_PROTOCOL_MSG_SIZE}"
            )
        buf = data[:ROLE_PROTOCOL_MSG_SIZE]
        node_id = buf[0]
        role_claim = buf[1]
        role_bid = struct.unpack_from('<f', buf, 2)[0]
        auction_round = buf[6]
        return cls(
            node_id=node_id,
            role_claim=role_claim,
            role_bid=role_bid,
            auction_round=auction_round,
        )

    def __repr__(self) -> str:
        return (
            f"RoleMessage(node_id={self.node_id}, role_claim={self.role_claim}, "
            f"role_bid={self.role_bid:.4f}, auction_round={self.auction_round})"
        )


def encode_role_message(msg: RoleMessage) -> bytes:
    """Encode RoleMessage to bytes.

    Args:
        msg: RoleMessage to encode

    Returns:
        16-byte serialized message
    """
    return msg.to_bytes()


def decode_role_message(data: bytes) -> RoleMessage:
    """Decode RoleMessage from bytes.

    Args:
        data: Byte string to decode

    Returns:
        RoleMessage instance
    """
    return RoleMessage.from_bytes(data)
