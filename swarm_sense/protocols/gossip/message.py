"""Message schemas for gossip communication."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Union
import numpy as np


@dataclass
class GossipMessage:
    """Base gossip message header.

    All gossip messages share this header with metadata about the sender,
    current round, and representation type.
    """
    sender_id: int
    round: int
    representation: str  # "label_only" | "topk_logits" | "full_logits"


@dataclass
class LabelOnlyMessage(GossipMessage):
    """Label-only message: class index only.

    Bits: ceil(log2(num_classes)) per message
    Use case: Minimal bandwidth, captures only argmax prediction.
    """
    label: int  # 0 to num_classes-1

    def __init__(self, sender_id: int, round: int, label: int):
        super().__init__(sender_id=sender_id, round=round, representation="label_only")
        self.label = label


@dataclass
class TopKLogitsMessage(GossipMessage):
    """Top-k logits message with class indices and logit values.

    Bits: k * (ceil(log2(num_classes)) + 32) per message
    Use case: Partial logit information, better than label-only but
    lower bandwidth than full logits.
    """
    entries: List[Tuple[int, float]]  # [(class_idx, logit_value), ...]

    def __init__(self, sender_id: int, round: int, entries: List[Tuple[int, float]]):
        super().__init__(sender_id=sender_id, round=round, representation="topk_logits")
        self.entries = entries


@dataclass
class FullLogitsMessage(GossipMessage):
    """Full logits message with complete softmax logits.

    Bits: num_classes * 32 per message
    Use case: Maximum information transfer, approaches centralized
    performance with sufficient rounds.
    """
    logits: np.ndarray  # (num_classes,) float32

    def __init__(self, sender_id: int, round: int, logits: np.ndarray):
        super().__init__(sender_id=sender_id, round=round, representation="full_logits")
        self.logits = logits


def message_bits(representation: str, num_classes: int, top_k: int = 1) -> float:
    """Compute bits per message for a given representation type.

    Args:
        representation: "label_only" | "topk_logits" | "full_logits"
        num_classes: Number of classes (used for label index bit width)
        top_k: K value for topk_logits representation

    Returns:
        Estimated bits per message
    """
    if representation == "label_only":
        return float(np.ceil(np.log2(num_classes)))
    elif representation == "topk_logits":
        # k * (class_idx bits + logit_value bits)
        return float(top_k * (np.ceil(np.log2(num_classes)) + 32))
    elif representation == "full_logits":
        return float(num_classes * 32)
    else:
        raise ValueError(f"Unknown representation: {representation}")
