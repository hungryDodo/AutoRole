"""Two-round role auction for distributed specialist role assignment.

This module implements the CW-Gossip-Role protocol for distributed
role assignment among specialist nodes in a swarm.

Auction Protocol:
    Round 0: Nodes broadcast role claims + bid (confidence/quality metric)
    Round 1: Nodes submit updated bids based on competitors
    Round 2: Deterministic winner selection

The auction is designed to be resilient to message loss and does not
require synchronized rounds - nodes can participate at different rounds.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .role_message import RoleMessage


# Protocol states
AUCTION_ROUND_0 = 0
AUCTION_ROUND_1 = 1
AUCTION_ROUND_2 = 2
AUCTION_DECIDED = 3


@dataclass
class AuctionNode:
    """Per-node state during an auction round."""
    node_id: int
    role_claim: int
    role_bid: float
    updated_bid: Optional[float] = None


@dataclass
class AuctionResult:
    """Result of a completed role auction."""
    winner_id: int
    winning_role: int
    winning_bid: float
    all_bids: Dict[int, float]  # node_id -> final bid


class RoleAuctionRunner:
    """Two-round role auction for distributed role assignment.

    This implements a simple auction where nodes bid for roles,
    with updated bids in round 1 based on observed competitors.

    Attributes:
        num_roles: Number of available roles (typically 3: wrist, chest, ankle)
        round_timeout: Maximum rounds before force-deciding (for async participation)
    """

    def __init__(
        self,
        num_roles: int = 3,
        round_timeout: int = 10,
    ):
        """Initialize the role auction runner.

        Args:
            num_roles: Number of available roles
            round_timeout: Rounds before force-deciding if incomplete
        """
        self.num_roles = num_roles
        self.round_timeout = round_timeout
        self._reset()

    def _reset(self) -> None:
        """Reset auction state."""
        self.state = AUCTION_ROUND_0
        self.nodes: Dict[int, AuctionNode] = {}
        self.role_claims: Dict[int, int] = {}  # node_id -> role_claimed
        self.rounds_elapsed = 0
        self.auction_started = False

    def start_auction(self) -> List[RoleMessage]:
        """Start a new auction (Round 0).

        Returns list of initial RoleMessages to broadcast.
        """
        self._reset()
        self.state = AUCTION_ROUND_0
        self.auction_started = True
        return []

    def submit_bid(self, node_id: int, role_claim: int, bid: float) -> None:
        """Submit an initial bid for a node.

        Args:
            node_id: ID of the bidding node
            role_claim: Role this node is claiming
            bid: Initial bid value (higher = better)
        """
        if self.state != AUCTION_ROUND_0:
            raise ValueError(
                f"Cannot submit initial bid in state {self.state}, "
                "must be in AUCTION_ROUND_0"
            )
        if node_id in self.nodes:
            raise ValueError(f"Node {node_id} already submitted a bid")

        self.nodes[node_id] = AuctionNode(
            node_id=node_id,
            role_claim=role_claim,
            role_bid=bid,
        )
        self.role_claims[node_id] = role_claim

    def get_round0_broadcasts(self) -> List[RoleMessage]:
        """Get Round 0 broadcast messages for all nodes.

        Returns:
            List of RoleMessage (one per node with submitted bid)
        """
        if self.state != AUCTION_ROUND_0:
            return []

        messages = []
        for node in self.nodes.values():
            msg = RoleMessage(
                node_id=node.node_id,
                role_claim=node.role_claim,
                role_bid=node.role_bid,
                auction_round=0,
            )
            messages.append(msg)
        return messages

    def receive_round0_messages(self, messages: List[RoleMessage]) -> None:
        """Process received Round 0 messages from competitors.

        Args:
            messages: List of RoleMessages received from other nodes
        """
        if self.state != AUCTION_ROUND_0:
            return

        # Record competitor info for bid updating
        for msg in messages:
            if msg.auction_round == 0 and msg.node_id not in self.nodes:
                self.nodes[msg.node_id] = AuctionNode(
                    node_id=msg.node_id,
                    role_claim=msg.role_claim,
                    role_bid=msg.role_bid,
                )
                self.role_claims[msg.node_id] = msg.role_claim

    def transition_to_round1(self) -> None:
        """Transition from Round 0 to Round 1."""
        if not self.auction_started:
            raise ValueError("Auction not started, call start_auction() first")
        if self.state != AUCTION_ROUND_0:
            raise ValueError(f"Cannot transition to round 1 from state {self.state}")
        self.state = AUCTION_ROUND_1
        self.rounds_elapsed += 1

    def submit_updated_bid(self, node_id: int, updated_bid: float) -> None:
        """Submit an updated bid in Round 1.

        Args:
            node_id: ID of the bidding node
            updated_bid: Updated bid value based on competitor information
        """
        if self.state != AUCTION_ROUND_1:
            raise ValueError(
                f"Cannot submit updated bid in state {self.state}, "
                "must be in AUCTION_ROUND_1"
            )
        if node_id not in self.nodes:
            raise ValueError(f"Node {node_id} not in auction")

        self.nodes[node_id].updated_bid = updated_bid

    def get_round1_messages(self) -> List[RoleMessage]:
        """Get Round 1 messages for nodes with updated bids.

        Returns:
            List of RoleMessages with updated bids
        """
        if self.state != AUCTION_ROUND_1:
            return []

        messages = []
        for node in self.nodes.values():
            if node.updated_bid is not None:
                msg = RoleMessage(
                    node_id=node.node_id,
                    role_claim=node.role_claim,
                    role_bid=node.updated_bid,
                    auction_round=1,
                )
                messages.append(msg)
        return messages

    def receive_round1_messages(self, messages: List[RoleMessage]) -> None:
        """Process received Round 1 messages from competitors.

        Args:
            messages: List of RoleMessages received from other nodes
        """
        if self.state != AUCTION_ROUND_1:
            return

        for msg in messages:
            if msg.auction_round == 1 and msg.node_id in self.nodes:
                self.nodes[msg.node_id].updated_bid = msg.role_bid

    def transition_to_round2(self) -> None:
        """Transition from Round 1 to Round 2 (final decision)."""
        if self.state != AUCTION_ROUND_1:
            raise ValueError(f"Cannot transition to round 2 from state {self.state}")
        self.state = AUCTION_ROUND_2
        self.rounds_elapsed += 1

    def decide_winner(self) -> AuctionResult:
        """Run deterministic winner selection (Round 2).

        Selection algorithm:
        - For each role, find the node with the highest (updated or initial) bid
        - Assign each role to its highest bidder
        - If multiple nodes bid for the same role, resolve by lowest node_id

        Returns:
            AuctionResult with winner information
        """
        if self.state == AUCTION_DECIDED:
            # Already decided, return cached result
            return self._cached_result

        if self.state not in (AUCTION_ROUND_1, AUCTION_ROUND_2):
            raise ValueError(
                f"Cannot decide winner in state {self.state}, "
                "must be in AUCTION_ROUND_1 or AUCTION_ROUND_2"
            )

        # Use updated bid if available, otherwise initial bid
        final_bids: Dict[int, float] = {}
        for node_id, node in self.nodes.items():
            final_bids[node_id] = node.updated_bid if node.updated_bid is not None else node.role_bid

        # Find winner for each role
        role_winners: Dict[int, Tuple[int, float]] = {}  # role -> (node_id, bid)

        for node_id, node in self.nodes.items():
            bid = final_bids[node_id]
            role = node.role_claim

            if role not in role_winners:
                role_winners[role] = (node_id, bid)
            else:
                # Compare: higher bid wins, tie-break by lower node_id
                existing_node, existing_bid = role_winners[role]
                if bid > existing_bid or (bid == existing_bid and node_id < existing_node):
                    role_winners[role] = (node_id, bid)

        # Select overall winner (highest bid across all roles)
        winner_id = None
        winning_role = None
        winning_bid = float('-inf')

        for role, (node_id, bid) in role_winners.items():
            if bid > winning_bid or (bid == winning_bid and (winner_id is None or node_id < winner_id)):
                winner_id = node_id
                winning_role = role
                winning_bid = bid

        if winner_id is None:
            raise RuntimeError("No winner found - auction state inconsistent")

        self._cached_result = AuctionResult(
            winner_id=winner_id,
            winning_role=winning_role,
            winning_bid=winning_bid,
            all_bids=final_bids,
        )
        self.state = AUCTION_DECIDED
        return self._cached_result

    @property
    def protocol_state(self) -> int:
        """Get current protocol state."""
        return self.state

    def get_state_name(self) -> str:
        """Get human-readable protocol state name."""
        state_names = {
            AUCTION_ROUND_0: "AUCTION_ROUND_0",
            AUCTION_ROUND_1: "AUCTION_ROUND_1",
            AUCTION_ROUND_2: "AUCTION_ROUND_2",
            AUCTION_DECIDED: "AUCTION_DECIDED",
        }
        return state_names.get(self.state, f"UNKNOWN({self.state})")


def auction_select(
    node_bids: Dict[int, Tuple[int, float]],
) -> Tuple[int, int, float]:
    """Select winner from a dictionary of node bids.

    This is a simplified single-shot version for testing and
    when all bids are available at once.

    Args:
        node_bids: Dict mapping node_id -> (role_claim, bid)

    Returns:
        Tuple of (winner_id, winning_role, winning_bid)
    """
    winner_id = None
    winning_role = None
    winning_bid = float('-inf')

    for node_id, (role, bid) in node_bids.items():
        if bid > winning_bid or (bid == winning_bid and (winner_id is None or node_id < winner_id)):
            winner_id = node_id
            winning_role = role
            winning_bid = bid

    if winner_id is None:
        raise ValueError("No bids provided")

    return winner_id, winning_role, winning_bid
