"""
Tests for confidence-weighted gossip update logic.

Run with: PYTHONPATH=. pytest tests/test_phase4_22_cw_gossip_update.py -v
"""

import pytest
from swarm_sense.gossip.cw_gossip_update import cw_gossip_update, THRESHOLD_Q


class TestCWGossipUpdate:
    """Test suite for confidence-weighted gossip update decisions."""

    def test_local_strong_margin_wins(self):
        """Local margin >= threshold and > remote margin should win."""
        # local: margin 300 (>= 200 threshold), remote: margin 100
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=500,
            local_margin_q=300,
            remote_label=2,
            remote_confidence_q=800,
            remote_margin_q=100,
        )
        assert result == (1, 500, 300)

    def test_remote_strong_margin_wins(self):
        """Remote margin >= threshold and > local margin should win."""
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=800,
            local_margin_q=100,
            remote_label=2,
            remote_confidence_q=500,
            remote_margin_q=300,
        )
        assert result == (2, 500, 300)

    def test_same_label_uses_higher_margin(self):
        """When labels match, higher margin wins even if confidence differs."""
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=300,  # lower confidence
            local_margin_q=250,      # higher margin
            remote_label=1,          # same label
            remote_confidence_q=800, # higher confidence
            remote_margin_q=200,     # lower margin
        )
        # Both >= threshold, same label, higher margin wins
        assert result == (1, 300, 250)

    def test_tie_break_by_confidence(self):
        """When margins are tied, higher confidence should win."""
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=600,
            local_margin_q=200,  # same as remote
            remote_label=2,
            remote_confidence_q=800,  # higher confidence
            remote_margin_q=200,  # same as local
        )
        assert result == (2, 800, 200)

    def test_tie_break_by_node_id(self):
        """When margins and confidence are tied, lower node_id wins."""
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=500,
            local_margin_q=200,
            remote_label=2,
            remote_confidence_q=500,  # same confidence
            remote_margin_q=200,       # same margin
            local_node_id=5,
            remote_node_id=3,  # lower node_id should win
        )
        assert result == (2, 500, 200)  # remote wins due to lower node_id

    def test_confidence_fallback(self):
        """When neither has strong margin, fallback to higher confidence."""
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=900,  # higher confidence
            local_margin_q=50,        # below threshold
            remote_label=2,
            remote_confidence_q=400,  # lower confidence
            remote_margin_q=30,       # below threshold
        )
        # Neither >= threshold, local has higher margin (50 > 30), so local wins
        assert result == (1, 900, 50)

    def test_both_below_threshold_higher_margin_wins(self):
        """When both below threshold, higher margin still wins."""
        result = cw_gossip_update(
            local_label=1,
            local_confidence_q=200,
            local_margin_q=150,  # below threshold but higher
            remote_label=2,
            remote_confidence_q=900,
            remote_margin_q=80,   # below threshold and lower
        )
        assert result == (1, 200, 150)

    def test_threshold_constant(self):
        """Verify threshold is correctly set to 200 (Q10 = 0.2)."""
        assert THRESHOLD_Q == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])