"""Backbone manager for shared backbone weights.

The backbone is stored in Flash and loaded into SRAM arena for inference.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Optional

from .flash_store import FlashModelStore, ModelType, StoredModel

logger = logging.getLogger(__name__)


@dataclass
class BackboneMetadata:
    """Metadata for loaded backbone."""
    name: str
    num_params: int
    memory_footprint: int  # bytes in SRAM
    flash_offset: int
    size: int
    checksum: str
    is_loaded: bool = False
    load_time_ms: float = 0.0


class BackboneManager:
    """Manages shared backbone model in Flash storage.

    The backbone is the shared feature extraction part of the network
    that all role heads depend on. It is stored persistently in Flash
    and loaded into SRAM arena when needed for inference.
    """

    DEFAULT_BACKBONE_NAME = "backbone_v1"
    SRAM_ARENA_OFFSET = 0x20000000  # Example SRAM arena base

    def __init__(self, flash_store: FlashModelStore):
        """Initialize backbone manager.

        Args:
            flash_store: Flash storage interface
        """
        self._flash_store = flash_store
        self._loaded_backbone: Optional[BackboneMetadata] = None
        self._sram_buffer: Optional[bytes] = None
        self._cache_hits = 0
        self._cache_misses = 0

    def register_backbone(
        self,
        name: str,
        data: bytes,
        flash_offset: int,
        num_params: Optional[int] = None,
        memory_footprint: Optional[int] = None,
    ) -> StoredModel:
        """Register a backbone in Flash storage.

        Args:
            name: Backbone name
            data: Backbone binary data
            flash_offset: Offset in Flash
            num_params: Number of parameters
            memory_footprint: SRAM footprint during inference

        Returns:
            StoredModel metadata
        """
        return self._flash_store.register_model(
            name=name,
            model_type=ModelType.BACKBONE,
            data=data,
            flash_offset=flash_offset,
            num_params=num_params,
            memory_footprint=memory_footprint,
        )

    def load_backbone(self, name: str) -> Optional[BackboneMetadata]:
        """Load backbone from Flash into SRAM arena.

        Args:
            name: Backbone name

        Returns:
            BackboneMetadata if loaded successfully, None otherwise
        """
        model = self._flash_store.get_model(name)
        if not model:
            logger.error(f"Backbone '{name}' not found in storage")
            return None

        if model.model_type != ModelType.BACKBONE:
            logger.error(f"Model '{name}' is not a backbone")
            return None

        # Read from Flash
        data = self._flash_store.read_model(name)
        if data is None:
            logger.error(f"Failed to read backbone '{name}' from Flash")
            return None

        # Validate checksum
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != model.checksum:
            logger.error(f"Backbone '{name}' checksum mismatch")
            return None

        # Load into SRAM arena (mock)
        import time
        start = time.time()

        # In real implementation, this would copy to SRAM arena
        self._sram_buffer = bytearray(data)
        load_time = (time.time() - start) * 1000

        metadata = BackboneMetadata(
            name=name,
            num_params=model.num_params or 0,
            memory_footprint=model.memory_footprint or len(data),
            flash_offset=model.flash_offset,
            size=model.size,
            checksum=model.checksum,
            is_loaded=True,
            load_time_ms=load_time,
        )
        self._loaded_backbone = metadata
        self._cache_misses += 1

        logger.info(f"Loaded backbone '{name}' in {load_time:.2f}ms")
        return metadata

    def get_loaded_backbone(self) -> Optional[BackboneMetadata]:
        """Get metadata for currently loaded backbone.

        Returns:
            BackboneMetadata or None if no backbone loaded
        """
        return self._loaded_backbone

    def get_sram_buffer(self) -> Optional[bytes]:
        """Get the SRAM buffer containing the loaded backbone.

        Returns:
            Backbone data in SRAM or None if not loaded
        """
        return bytes(self._sram_buffer) if self._sram_buffer else None

    def unload_backbone(self):
        """Unload backbone from SRAM, freeing memory."""
        if self._sram_buffer:
            # In real implementation, would free SRAM arena
            self._sram_buffer = None
        self._loaded_backbone = None
        logger.info("Backbone unloaded from SRAM")

    def validate_backbone_integrity(self, name: str) -> bool:
        """Validate backbone integrity after loading.

        Args:
            name: Backbone name

        Returns:
            True if checksum is valid, False otherwise
        """
        return self._flash_store.validate_checksum(name)

    def get_cache_stats(self) -> dict[str, int]:
        """Get cache statistics.

        Returns:
            Dictionary with cache_hits and cache_misses
        """
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    def list_available_backbones(self) -> list[StoredModel]:
        """List all backbones available in Flash storage.

        Returns:
            List of backbone models
        """
        return self._flash_store.list_models(model_type=ModelType.BACKBONE)
