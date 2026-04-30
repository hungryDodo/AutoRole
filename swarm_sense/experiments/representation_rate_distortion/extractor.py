"""Representation extractors for rate-distortion analysis.

Supported representations:
  - label_only: argmax class index
  - full_logits: raw softmax logits
  - topk_logits: top-k logits only (k=1,2,3)
  - embedding: penultimate hidden representation (placeholder)
  - prototype_id: nearest prototype index (placeholder)
  - binary_code: quantized binary embedding (placeholder)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class RepresentationExtractor(ABC):
    @abstractmethod
    def extract(self, logits: torch.Tensor, embedding: torch.Tensor = None) -> np.ndarray:
        """Extract representation from model output."""

    @abstractmethod
    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        """Estimated bits per window for this representation."""


class LabelOnly(RepresentationExtractor):
    name = "label_only"

    def extract(self, logits: torch.Tensor, embedding=None) -> np.ndarray:
        return logits.argmax(dim=1).cpu().numpy()

    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        return float(np.ceil(np.log2(num_classes)))


class FullLogits(RepresentationExtractor):
    name = "full_logits"

    def extract(self, logits: torch.Tensor, embedding=None) -> np.ndarray:
        return logits.cpu().numpy()

    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        return float(num_classes * 32)  # float32


class TopKLogits(RepresentationExtractor):
    name = "topk_logits"

    def __init__(self, k: int = 1):
        self.k = k

    def extract(self, logits: torch.Tensor, embedding=None) -> np.ndarray:
        # Return (N, k, 2): [class_idx, logit_value] per row for each sample
        top_vals, top_idx = torch.topk(logits, k=self.k, dim=1)
        top_idx_float = top_idx.float()
        return torch.stack([top_idx_float, top_vals], dim=2).cpu().numpy()

    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        # top_k indices: log2(num_classes) each, values: 32 bits each
        return float(self.k * (np.ceil(np.log2(num_classes)) + 32))


class EmbeddingExtractor(RepresentationExtractor):
    name = "embedding"

    def extract(self, logits: torch.Tensor, embedding: torch.Tensor) -> np.ndarray:
        return embedding.cpu().numpy()

    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        return float(embedding_dim * 32)


class PrototypeIDExtractor(RepresentationExtractor):
    name = "prototype_id"

    def extract(self, logits: torch.Tensor, embedding=None) -> np.ndarray:
        # Placeholder: use argmax as prototype ID
        return logits.argmax(dim=1).cpu().numpy()

    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        return float(np.ceil(np.log2(num_classes)))


class BinaryCodeExtractor(RepresentationExtractor):
    name = "binary_code"

    def extract(self, logits: torch.Tensor, embedding: torch.Tensor = None) -> np.ndarray:
        # Placeholder: quantize logits to binary sign
        return (logits > 0).cpu().numpy().astype(np.int8)

    def estimated_bits(self, num_classes: int, embedding_dim: int = 0, top_k: int = 1) -> float:
        return float(num_classes)


_REPRESENTATION_REGISTRY: dict = {}


def register_representation(name: str, cls: type) -> None:
    _REPRESENTATION_REGISTRY[name] = cls


def get_extractor(name: str, **kwargs) -> RepresentationExtractor:
    if name == "label_only":
        return LabelOnly()
    elif name == "full_logits":
        return FullLogits()
    elif name == "topk_logits":
        k = kwargs.get("top_k", 1)
        return TopKLogits(k=k)
    elif name == "embedding":
        return EmbeddingExtractor()
    elif name == "prototype_id":
        return PrototypeIDExtractor()
    elif name == "binary_code":
        return BinaryCodeExtractor()
    else:
        raise ValueError(f"Unknown representation: {name}. Available: {list(_REPRESENTATION_REGISTRY.keys()) + ['topk_logits']}")


def list_representations() -> List[str]:
    return ["label_only", "full_logits", "topk_logits", "embedding", "prototype_id", "binary_code"]
