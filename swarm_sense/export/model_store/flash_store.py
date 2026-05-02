"""Flash-based model storage interface for AutoRole v3.

Flash Layout:
- Factory: firmware (3MB profiler / 2MB release)
- backbone_model: 1MB FAT partition — shared backbone weights
- role_heads: 1MB FAT partition — all perception role heads
- role_registry: 64KB NVS — role assignment persistence
- spare: remainder

Storage Hierarchy:
1. Flash (persistent): backbone + all role heads survive power cycle
2. PSRAM (cold): fallback buffers, profiling data, cold inference buffers
3. SRAM (hot): tensor arena for active inference, hot model weights
"""

from __future__ import annotations

import hashlib
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class ModelType(Enum):
    """Model type enumeration."""
    BACKBONE = "backbone"
    ROLE_HEAD = "role_head"


@dataclass
class StoredModel:
    """Metadata for a stored model."""
    name: str
    model_type: ModelType
    flash_offset: int
    size: int
    checksum: str
    last_modified: float = field(default_factory=time.time)
    role_id: Optional[str] = None  # Only for role heads
    num_params: Optional[int] = None
    memory_footprint: Optional[int] = None  # bytes in SRAM during inference


class FlashModelStore:
    """Interface to Flash storage for model blobs.

    This class provides read-only access to models stored in Flash.
    In production on ESP32, this would use FATFS via VFS.
    For testing/host, we mock the Flash with regular files.
    """

    PARTITION_SIZES = {
        "factory": 3 * 1024 * 1024,      # 3MB profiler firmware
        "backbone_model": 1 * 1024 * 1024,  # 1MB
        "role_heads": 1 * 1024 * 1024,       # 1MB
        "role_registry": 64 * 1024,         # 64KB NVS
        "spare": 0,                           # remainder
    }

    FLASH_BASE = 0x10000000  # Example Flash base address

    def __init__(self, mock_flash_path: Optional[Path] = None):
        """Initialize Flash model store.

        Args:
            mock_flash_path: If provided, use this directory as mock Flash
                           for host testing. Otherwise use real ESP32 calls.
        """
        self._mock_flash = mock_flash_path
        self._models: dict[str, StoredModel] = {}
        self._mock_flash_data: dict[str, bytes] = {}

        if self._mock_flash:
            self._mock_flash.mkdir(parents=True, exist_ok=True)
            self._load_mock_flash_index()

    def _load_mock_flash_index(self):
        """Load model index from mock Flash."""
        index_file = self._mock_flash / ".model_index"
        if index_file.exists():
            import json
            with open(index_file) as f:
                data = json.load(f)
                for name, info in data.items():
                    self._models[name] = StoredModel(
                        name=info["name"],
                        model_type=ModelType[info["model_type"]],
                        flash_offset=info["flash_offset"],
                        size=info["size"],
                        checksum=info["checksum"],
                        last_modified=info.get("last_modified", time.time()),
                        role_id=info.get("role_id"),
                        num_params=info.get("num_params"),
                        memory_footprint=info.get("memory_footprint"),
                    )
            # Load mock data
            for name in self._models:
                data_file = self._mock_flash / f"{name}.bin"
                if data_file.exists():
                    with open(data_file, "rb") as f:
                        self._mock_flash_data[name] = f.read()

    def _save_mock_flash_index(self):
        """Save model index to mock Flash."""
        if not self._mock_flash:
            return
        index_file = self._mock_flash / ".model_index"
        import json
        data = {}
        for name, model in self._models.items():
            data[name] = {
                "name": model.name,
                "model_type": model.model_type.name,
                "flash_offset": model.flash_offset,
                "size": model.size,
                "checksum": model.checksum,
                "last_modified": model.last_modified,
                "role_id": model.role_id,
                "num_params": model.num_params,
                "memory_footprint": model.memory_footprint,
            }
        with open(index_file, "w") as f:
            json.dump(data, f, indent=2)

    def register_model(
        self,
        name: str,
        model_type: ModelType,
        data: bytes,
        flash_offset: int,
        role_id: Optional[str] = None,
        num_params: Optional[int] = None,
        memory_footprint: Optional[int] = None,
    ) -> StoredModel:
        """Register a model in the store.

        Args:
            name: Model name
            model_type: Type of model (backbone or role_head)
            data: Model binary data
            flash_offset: Offset in Flash where model is stored
            role_id: Role ID (required for role heads)
            num_params: Number of parameters
            memory_footprint: SRAM footprint during inference

        Returns:
            StoredModel metadata
        """
        checksum = hashlib.sha256(data).hexdigest()
        model = StoredModel(
            name=name,
            model_type=model_type,
            flash_offset=flash_offset,
            size=len(data),
            checksum=checksum,
            last_modified=time.time(),
            role_id=role_id,
            num_params=num_params,
            memory_footprint=memory_footprint,
        )
        self._models[name] = model
        self._mock_flash_data[name] = data

        if self._mock_flash:
            # Write mock data file
            data_file = self._mock_flash / f"{name}.bin"
            with open(data_file, "wb") as f:
                f.write(data)
            self._save_mock_flash_index()

        return model

    def list_models(self, model_type: Optional[ModelType] = None) -> list[StoredModel]:
        """List stored models.

        Args:
            model_type: Filter by type (optional)

        Returns:
            List of stored models
        """
        if model_type is None:
            return list(self._models.values())
        return [m for m in self._models.values() if m.model_type == model_type]

    def get_model(self, name: str) -> Optional[StoredModel]:
        """Get model metadata by name.

        Args:
            name: Model name

        Returns:
            StoredModel metadata or None if not found
        """
        return self._models.get(name)

    def get_model_size(self, name: str) -> int:
        """Get model size in bytes.

        Args:
            name: Model name

        Returns:
            Size in bytes, -1 if not found
        """
        model = self._models.get(name)
        return model.size if model else -1

    def get_last_modified(self, name: str) -> float:
        """Get model last modified timestamp.

        Args:
            name: Model name

        Returns:
            Unix timestamp, 0 if not found
        """
        model = self._models.get(name)
        return model.last_modified if model else 0.0

    def read_model(self, name: str) -> Optional[bytes]:
        """Read model blob from storage.

        Args:
            name: Model name

        Returns:
            Model binary data or None if not found
        """
        if self._mock_flash:
            return self._mock_flash_data.get(name)

        # Real ESP32 implementation would use FATFS vfs read
        # For now, return None to indicate not implemented
        return None

    def validate_checksum(self, name: str) -> bool:
        """Validate model checksum.

        Args:
            name: Model name

        Returns:
            True if checksum matches, False otherwise
        """
        model = self._models.get(name)
        if not model:
            return False

        data = self.read_model(name)
        if data is None:
            return False

        checksum = hashlib.sha256(data).hexdigest()
        return checksum == model.checksum

    def get_flash_offset(self, name: str) -> int:
        """Get Flash offset for a model.

        Args:
            name: Model name

        Returns:
            Flash offset in bytes, -1 if not found
        """
        model = self._models.get(name)
        return model.flash_offset if model else -1

    def get_partition_info(self) -> dict[str, int]:
        """Get partition layout information.

        Returns:
            Dictionary of partition name -> size in bytes
        """
        return self.PARTITION_SIZES.copy()
