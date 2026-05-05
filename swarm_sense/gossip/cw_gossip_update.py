"""
Confidence-Weighted Gossip Update Logic

Implements margin-based specialist selection with confidence weighting
for firmware-integrated gossip protocol.

Decision rule:
  a. If local_margin_q >= threshold and (local_margin_q > remote_margin_q or local_label == remote_label): use local
  b. If remote_margin_q >= threshold and (remote_margin_q > local_margin_q or local_label == remote_label): use remote
  c. If tie on margin: use higher confidence
  d. If tie on confidence: use lower node_id (deterministic tie-break)
"""

THRESHOLD_Q = 200  # 0.2 in Q10 scale


def cw_gossip_update(
    local_label: int,
    local_confidence_q: int,
    local_margin_q: int,
    remote_label: int,
    remote_confidence_q: int,
    remote_margin_q: int,
    local_node_id: int = 0,
    remote_node_id: int = 1,
) -> tuple[int, int, int]:
    """
    Compute confidence-weighted gossip update decision.

    Args:
        local_label: Local node's predicted label
        local_confidence_q: Local confidence in Q10 scale (0-1023 typically)
        local_margin_q: Local margin in Q10 scale
        remote_label: Remote node's predicted label
        remote_confidence_q: Remote confidence in Q10 scale
        remote_margin_q: Remote margin in Q10 scale
        local_node_id: Local node identifier (for deterministic tie-break)
        remote_node_id: Remote node identifier (for deterministic tie-break)

    Returns:
        (decision_label, decision_confidence_q, decision_margin_q)

    Decision rules (in order):
      1. If local_margin_q >= THRESHOLD_Q and local_margin_q > remote_margin_q: use local
      2. If local_margin_q >= THRESHOLD_Q and local_label == remote_label: use local (strong agreement)
      3. If remote_margin_q >= THRESHOLD_Q and remote_margin_q > local_margin_q: use remote
      4. If remote_margin_q >= THRESHOLD_Q and local_label == remote_label: use remote (strong agreement)
      5. If tie on margin: use higher confidence
      6. If tie on confidence: use lower node_id
    """
    # Rule 1: Local strong margin wins
    if local_margin_q >= THRESHOLD_Q and local_margin_q > remote_margin_q:
        return (local_label, local_confidence_q, local_margin_q)

    # Rule 2: Local strong margin + same label (agreement boost)
    if local_margin_q >= THRESHOLD_Q and local_label == remote_label:
        return (local_label, local_confidence_q, local_margin_q)

    # Rule 3: Remote strong margin wins
    if remote_margin_q >= THRESHOLD_Q and remote_margin_q > local_margin_q:
        return (remote_label, remote_confidence_q, remote_margin_q)

    # Rule 4: Remote strong margin + same label (agreement boost)
    if remote_margin_q >= THRESHOLD_Q and local_label == remote_label:
        return (remote_label, remote_confidence_q, remote_margin_q)

    # Rule 5: Tie on margin - use higher confidence
    if local_margin_q == remote_margin_q:
        if local_confidence_q > remote_confidence_q:
            return (local_label, local_confidence_q, local_margin_q)
        elif remote_confidence_q > local_confidence_q:
            return (remote_label, remote_confidence_q, remote_margin_q)
        else:
            # Rule 6: Tie on confidence - use lower node_id
            if local_node_id <= remote_node_id:
                return (local_label, local_confidence_q, local_margin_q)
            else:
                return (remote_label, remote_confidence_q, remote_margin_q)

    # General fallback: higher margin wins
    if local_margin_q > remote_margin_q:
        return (local_label, local_confidence_q, local_margin_q)
    else:
        return (remote_label, remote_confidence_q, remote_margin_q)