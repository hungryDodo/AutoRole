"""Role head manager for perception role heads.

Role heads are stored in Flash and loaded into SRAM when needed.
Each role head corresponds to a specific perception capability.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .flash_store import FlashModelStore, ModelType, StoredModel

logger = logging.getLogger(__name__)


@dataclass
class RoleHeadMetadata:
    """Metadata for a role head."""
    name: str
    role_id: str
    num_params: int
    memory_footprint: int  # bytes in SRAM during inference
    flash_offset: int
    size: int
    checksum: str
    is_loaded: bool = False
    load_time_ms: float = 0.0


class RoleHeadManager:
    """Manages role heads in Flash storage.

    Role heads are perception-specific output heads that use the
    shared backbone features. Each role head is stored persistently
    in Flash and loaded into SRAM on demand.
    """

    def __init__(self, flash_store: FlashModelStore):
        """Initialize role head manager.

        Args:
            flash_store: Flash storage interface
        """
        self._flash_store = flash_store
        self._loaded_heads: dict[str, RoleHeadMetadata] = {}
        self._sram_buffers: dict[str, bytes] = {}

    def register_role_head(
        self,
        name: str,
        role_id: str,
        data: bytes,
        flash_offset: int,
        num_params: Optional[int] = None,
        memory_footprint: Optional[int] = None,
    ) -> StoredModel:
        """Register a role head in Flash storage.

        Args:
            name: Role head name
            role_id: Role identifier
            data: Role head binary data
            flash_offset: Offset in Flash
            num_params: Number of parameters
            memory_footprint: SRAM footprint during inference

        Returns:
            StoredModel metadata
        """
        if not role_id:
            raise ValueError("role_id is required for role heads")

        return self._flash_store.register_model(
            name=name,
            model_type=ModelType.ROLE_HEAD,
            data=data,
            flash_offset=flash_offset,
            role_id=role_id,
            num_params=num_params,
            memory_footprint=memory_footprint,
        )

    def load_role_head(self, name: str) -> Optional[RoleHeadMetadata]:
        """Load a role head from Flash into SRAM.

        Args:
            name: Role head name

        Returns:
            RoleHeadMetadata if loaded successfully, None otherwise
        """
        model = self._flash_store.get_model(name)
        if not model:
            logger.error(f"Role head '{name}' not found in storage")
            return None

        if model.model_type != ModelType.ROLE_HEAD:
            logger.error(f"Model '{name}' is not a role head")
            return None

        if not model.role_id:
            logger.error(f"Role head '{name}' has no role_id")
            return None

        # Read from Flash
        data = self._flash_store.read_model(name)
        if data is None:
            logger.error(f"Failed to read role head '{name}' from Flash")
            return None

        # Load into SRAM (mock)
        import time
        start = time.time()

        self._sram_buffers[name] = bytes(data)
        load_time = (time.time() - start) * 1000

        metadata = RoleHeadMetadata(
            name=name,
            role_id=model.role_id,
            num_params=model.num_params or 0,
            memory_footprint=model.memory_footprint or len(data),
            flash_offset=model.flash_offset,
            size=model.size,
            checksum=model.checksum,
            is_loaded=True,
            load_time_ms=load_time,
        )
        self._loaded_heads[name] = metadata

        logger.info(f"Loaded role head '{name}' (role={model.role_id}) in {load_time:.2f}ms")
        return metadata

    def unload_role_head(self, name: str):
        """Unload a role head from SRAM.

        Args:
            name: Role head name
        """
        if name in self._sram_buffers:
            del self._sram_buffers[name]
        if name in self._loaded_heads:
            self._loaded_heads[name].is_loaded = False
        logger.info(f"Role head '{name}' unloaded from SRAM")

    def get_role_head(self, name: str) -> Optional[RoleHeadMetadata]:
        """Get metadata for a loaded role head.

        Args:
            name: Role head name

        Returns:
            RoleHeadMetadata or None if not loaded
        """
        return self._loaded_heads.get(name)

    def get_sram_buffer(self, name: str) -> Optional[bytes]:
        """Get the SRAM buffer for a role head.

        Args:
            name: Role head name

        Returns:
            Role head data in SRAM or None if not loaded
        """
        return self._sram_buffers.get(name)

    def list_role_heads(self, role_id: Optional[str] = None) -> list[StoredModel]:
        """List available role heads.

        Args:
            role_id: Filter by role ID (optional)

        Returns:
            List of role head models
        """
        heads = self._flash_store.list_models(model_type=ModelType.ROLE_HEAD)
        if role_id is not None:
            heads = [h for h in heads if h.role_id == role_id]
        return heads

    def list_loaded_heads(self) -> list[str]:
        """List names of currently loaded role heads.

        Returns:
            List of role head names
        """
        return [name for name, meta in self._loaded_heads.items() if meta.is_loaded]

    def get_total_sram_usage(self) -> int:
        """Get total SRAM usage for loaded role heads.

        Returns:
            Total bytes in SRAM
        """
        return sum(meta.memory_footprint for meta in self._loaded_heads.values() if meta.is_loaded)

    def validate_role_head(self, name: str) -> bool:
        """Validate role head checksum.

        Args:
            name: Role head name

        Returns:
            True if checksum is valid, False otherwise
        """
        return self._flash_store.validate_checksum(name)
