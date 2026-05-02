"""Tests for Phase 4.4-v3 CW-Gossip-Role Protocol Extension.

Tests verify:
- RoleMessage serialization round-trip
- auction_select() with 3 nodes
- Two-round auction winner selection
- Protocol state transitions
"""
import pytest
import struct

from swarm_sense.protocols.gossip.role_message import (
    RoleMessage,
    encode_role_message,
    decode_role_message,
    ROLE_PROTOCOL_MSG_SIZE,
)
from swarm_sense.protocols.gossip.role_auction import (
    RoleAuctionRunner,
    auction_select,
    AUCTION_ROUND_0,
    AUCTION_ROUND_1,
    AUCTION_ROUND_2,
    AUCTION_DECIDED,
    AuctionResult,
)


# --------------------------------------------------------------------------- #
# RoleMessage serialization tests
# --------------------------------------------------------------------------- #

class TestRoleMessageSerialization:
    """Test RoleMessage serialization round-trip."""

    def test_role_message_serialization_roundtrip(self):
        """RoleMessage -> bytes -> RoleMessage preserves all fields."""
        original = RoleMessage(
            node_id=1,
            role_claim=2,
            role_bid=0.95,
            auction_round=0,
        )
        encoded = original.to_bytes()
        assert len(encoded) == ROLE_PROTOCOL_MSG_SIZE
        decoded = RoleMessage.from_bytes(encoded)

        assert decoded.node_id == original.node_id
        assert decoded.role_claim == original.role_claim
        assert abs(decoded.role_bid - original.role_bid) < 1e-6
        assert decoded.auction_round == original.auction_round

    def test_role_message_roundtrip_all_rounds(self):
        """Verify round-trip for all auction rounds (0, 1, 2)."""
        for auction_round in [0, 1, 2]:
            msg = RoleMessage(
                node_id=2,
                role_claim=0,
                role_bid=0.5,
                auction_round=auction_round,
            )
            decoded = RoleMessage.from_bytes(msg.to_bytes())
            assert decoded.auction_round == auction_round

    def test_role_message_serialization_format(self):
        """Verify exact byte layout of serialized message."""
        msg = RoleMessage(
            node_id=1,
            role_claim=2,
            role_bid=0.95,
            auction_round=1,
        )
        data = msg.to_bytes()

        # Verify exact byte layout
        assert data[0] == 1   # node_id
        assert data[1] == 2   # role_claim
        # bytes 2-5: float32 (little-endian)
        unpacked_bid = struct.unpack('<f', data[2:6])[0]
        assert abs(unpacked_bid - 0.95) < 1e-6
        assert data[6] == 1   # auction_round
        # bytes 7-15: padding (should be zeros from struct.pack)

    def test_role_message_from_bytes_truncation_error(self):
        """from_bytes raises ValueError if data too short."""
        short_data = bytes([1, 2, 3, 4])  # only 4 bytes
        with pytest.raises(ValueError, match="Data too short"):
            RoleMessage.from_bytes(short_data)

    def test_encode_decode_functions(self):
        """Test encode/decode helper functions."""
        original = RoleMessage(
            node_id=0,
            role_claim=1,
            role_bid=0.123,
            auction_round=2,
        )
        encoded = encode_role_message(original)
        decoded = decode_role_message(encoded)

        assert decoded.node_id == original.node_id
        assert decoded.role_claim == original.role_claim
        assert decoded.auction_round == original.auction_round


# --------------------------------------------------------------------------- #
# auction_select() tests
# --------------------------------------------------------------------------- #

class TestAuctionSelect:
    """Test auction_select() with 3 nodes."""

    def test_auction_select_single_role(self):
        """auction_select picks highest bid."""
        node_bids = {
            0: (0, 0.8),   # node 0 bids role 0 with 0.8
            1: (0, 0.9),   # node 1 bids role 0 with 0.9
            2: (0, 0.7),   # node 2 bids role 0 with 0.7
        }
        winner_id, winning_role, winning_bid = auction_select(node_bids)

        assert winner_id == 1
        assert winning_role == 0
        assert abs(winning_bid - 0.9) < 1e-6

    def test_auction_select_different_roles(self):
        """auction_select picks highest bid across different roles."""
        node_bids = {
            0: (0, 0.8),   # node 0 bids role 0 with 0.8
            1: (1, 0.95),  # node 1 bids role 1 with 0.95
            2: (2, 0.85),  # node 2 bids role 2 with 0.85
        }
        winner_id, winning_role, winning_bid = auction_select(node_bids)

        assert winner_id == 1
        assert winning_role == 1
        assert abs(winning_bid - 0.95) < 1e-6

    def test_auction_select_tie_break_lowest_node_id(self):
        """Tie-break goes to lowest node_id."""
        node_bids = {
            0: (0, 1.0),
            1: (1, 1.0),  # same bid as node 0, but higher node_id
            2: (2, 0.5),
        }
        winner_id, winning_role, winning_bid = auction_select(node_bids)

        assert winner_id == 0  # lowest node_id wins tie
        assert abs(winning_bid - 1.0) < 1e-6

    def test_auction_select_three_nodes_three_roles(self):
        """Three nodes each claiming different roles."""
        node_bids = {
            0: (0, 0.8),   # wrist
            1: (1, 0.9),   # chest
            2: (2, 0.85),  # ankle
        }
        winner_id, winning_role, winning_bid = auction_select(node_bids)

        assert winner_id == 1
        assert winning_role == 1
        assert abs(winning_bid - 0.9) < 1e-6

    def test_auction_select_empty_raises(self):
        """Empty node_bids raises ValueError."""
        with pytest.raises(ValueError, match="No bids"):
            auction_select({})


# --------------------------------------------------------------------------- #
# Two-round auction winner selection tests
# --------------------------------------------------------------------------- #

class TestTwoRoundAuction:
    """Test two-round auction winner selection."""

    def test_auction_runner_initial_state(self):
        """Auction runner starts in ROUND_0 state."""
        runner = RoleAuctionRunner(num_roles=3)
        assert runner.protocol_state == AUCTION_ROUND_0

    def test_auction_runner_submit_bid_round0(self):
        """Submit bids in round 0."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()

        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.submit_bid(1, role_claim=1, bid=0.9)
        runner.submit_bid(2, role_claim=2, bid=0.85)

        broadcasts = runner.get_round0_broadcasts()
        assert len(broadcasts) == 3

        # Verify all broadcasts have auction_round=0
        for msg in broadcasts:
            assert msg.auction_round == 0

    def test_auction_runner_receive_round0_messages(self):
        """Process received Round 0 messages."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()

        # Node 0 submits bid and receives messages from others
        runner.submit_bid(0, role_claim=0, bid=0.8)

        competitor_messages = [
            RoleMessage(node_id=1, role_claim=1, role_bid=0.9, auction_round=0),
            RoleMessage(node_id=2, role_claim=2, role_bid=0.85, auction_round=0),
        ]
        runner.receive_round0_messages(competitor_messages)

        # Now runner has info about all 3 nodes
        broadcasts = runner.get_round0_broadcasts()
        assert len(broadcasts) == 3

    def test_auction_runner_transition_round1(self):
        """Transition from round 0 to round 1."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()

        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.transition_to_round1()

        assert runner.protocol_state == AUCTION_ROUND_1

    def test_auction_runner_submit_updated_bids(self):
        """Submit updated bids in round 1."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()

        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.submit_bid(1, role_claim=1, bid=0.9)
        runner.submit_bid(2, role_claim=2, bid=0.85)
        runner.transition_to_round1()

        # Submit updated bids based on competitor info
        runner.submit_updated_bid(0, updated_bid=0.92)
        runner.submit_updated_bid(1, updated_bid=0.88)  # node 1 lowers bid
        runner.submit_updated_bid(2, updated_bid=0.95)  # node 2 raises bid

        round1_messages = runner.get_round1_messages()
        assert len(round1_messages) == 3

    def test_auction_runner_full_two_round_auction(self):
        """Full two-round auction with winner determination."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()

        # Round 0: submit bids
        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.submit_bid(1, role_claim=1, bid=0.9)
        runner.submit_bid(2, role_claim=2, bid=0.85)

        # Simulate receiving competitor messages
        runner.receive_round0_messages([
            RoleMessage(node_id=1, role_claim=1, role_bid=0.9, auction_round=0),
            RoleMessage(node_id=2, role_claim=2, role_bid=0.85, auction_round=0),
        ])

        # Transition to round 1
        runner.transition_to_round1()

        # Round 1: submit updated bids
        runner.submit_updated_bid(0, updated_bid=0.92)
        runner.submit_updated_bid(1, updated_bid=0.88)
        runner.submit_updated_bid(2, updated_bid=0.95)

        # Transition to round 2
        runner.transition_to_round2()

        # Winner selection
        result = runner.decide_winner()

        assert isinstance(result, AuctionResult)
        assert result.winner_id == 2  # node 2 has highest updated bid
        assert result.winning_role == 2
        assert abs(result.winning_bid - 0.95) < 1e-6
        assert 0 in result.all_bids
        assert 1 in result.all_bids
        assert 2 in result.all_bids

    def test_auction_runner_decided_state_cached(self):
        """Decided state returns cached result."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()
        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.transition_to_round1()
        runner.transition_to_round2()
        result1 = runner.decide_winner()

        # Call again - should return same result
        result2 = runner.decide_winner()

        assert result1.winner_id == result2.winner_id
        assert result1.winning_role == result2.winning_role

    def test_auction_runner_invalid_state_transitions(self):
        """Invalid state transitions raise ValueError."""
        runner = RoleAuctionRunner(num_roles=3)

        # Cannot transition to round1 without starting
        with pytest.raises(ValueError):
            runner.transition_to_round1()

        runner.start_auction()

        # Cannot decide without going through rounds
        with pytest.raises(ValueError):
            runner.decide_winner()

    def test_auction_runner_submit_bid_wrong_state(self):
        """Submitting bid in wrong state raises ValueError."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()
        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.transition_to_round1()

        # Cannot submit initial bid in round 1
        with pytest.raises(ValueError, match="Cannot submit initial bid"):
            runner.submit_bid(1, role_claim=1, bid=0.9)


# --------------------------------------------------------------------------- #
# Protocol state transitions tests
# --------------------------------------------------------------------------- #

class TestProtocolStateTransitions:
    """Test protocol state machine transitions."""

    def test_state_names(self):
        """get_state_name returns correct names."""
        runner = RoleAuctionRunner()
        assert runner.get_state_name() == "AUCTION_ROUND_0"

        runner.start_auction()
        assert runner.get_state_name() == "AUCTION_ROUND_0"

        runner.submit_bid(0, role_claim=0, bid=0.5)
        runner.transition_to_round1()
        assert runner.get_state_name() == "AUCTION_ROUND_1"

        runner.transition_to_round2()
        assert runner.get_state_name() == "AUCTION_ROUND_2"

        runner.decide_winner()
        assert runner.get_state_name() == "AUCTION_DECIDED"

    def test_state_progression(self):
        """State progresses correctly through full auction."""
        runner = RoleAuctionRunner(num_roles=3)

        # Initial
        assert runner.protocol_state == AUCTION_ROUND_0

        runner.start_auction()
        runner.submit_bid(0, role_claim=0, bid=0.5)
        runner.submit_bid(1, role_claim=1, bid=0.6)
        runner.submit_bid(2, role_claim=2, bid=0.7)

        runner.transition_to_round1()
        assert runner.protocol_state == AUCTION_ROUND_1

        runner.submit_updated_bid(0, updated_bid=0.55)
        runner.submit_updated_bid(1, updated_bid=0.65)
        runner.submit_updated_bid(2, updated_bid=0.8)

        runner.transition_to_round2()
        assert runner.protocol_state == AUCTION_ROUND_2

        runner.decide_winner()
        assert runner.protocol_state == AUCTION_DECIDED

    def test_role_message_bytes_roundtrip_integration(self):
        """RoleMessage bytes work with auction runner."""
        runner = RoleAuctionRunner(num_roles=3)
        runner.start_auction()

        # Create messages via runner
        runner.submit_bid(0, role_claim=0, bid=0.8)
        runner.submit_bid(1, role_claim=1, bid=0.9)
        runner.submit_bid(2, role_claim=2, bid=0.7)

        broadcasts = runner.get_round0_broadcasts()

        # Serialize and deserialize
        for msg in broadcasts:
            data = msg.to_bytes()
            assert len(data) == ROLE_PROTOCOL_MSG_SIZE
            decoded = RoleMessage.from_bytes(data)
            assert decoded.node_id == msg.node_id
            assert decoded.role_claim == msg.role_claim
            assert abs(decoded.role_bid - msg.role_bid) < 1e-6
            assert decoded.auction_round == msg.auction_round
