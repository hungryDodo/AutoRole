"""Model Registry for tracking all models (backbone + role heads).

The Model Registry provides a unified view of all models and persists
role assignment information to NVS.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from .flash_store import FlashModelStore, ModelType, StoredModel

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Complete model information."""
    name: str
    model_type: str
    flash_offset: int
    size: int
    checksum: str
    last_modified: float
    role_id: Optional[str] = None
    num_params: Optional[int] = None
    memory_footprint: Optional[int] = None


class ModelRegistry:
    """Tracks all models (backbone + role heads) in the system.

    The registry provides:
    - Unified view of all stored models
    - Registration API for new models
    - Model metadata management
    - NVS persistence for role assignments
    """

    NVS_KEY = "role_registry"
    REGISTRY_FILE = "model_registry.json"

    def __init__(self, flash_store: FlashModelStore, nvs_persist_path: Optional[Path] = None):
        """Initialize model registry.

        Args:
            flash_store: Flash storage interface
            nvs_persist_path: Path for NVS persistence (mock file on host)
        """
        self._flash_store = flash_store
        self._nvs_persist_path = nvs_persist_path
        self._role_assignments: dict[str, str] = {}  # role_id -> model_name
        self._model_metadata: dict[str, ModelInfo] = {}

        if self._nvs_persist_path:
            self._nvs_persist_path.parent.mkdir(parents=True, exist_ok=True)
            self._load_nvs()

    def _load_nvs(self):
        """Load role assignments from NVS persistence."""
        if self._nvs_persist_path and self._nvs_persist_path.exists():
            with open(self._nvs_persist_path) as f:
                data = json.load(f)
                self._role_assignments = data.get("role_assignments", {})
                self._model_metadata = {
                    k: ModelInfo(**v) for k, v in data.get("model_metadata", {}).items()
                }

    def _save_nvs(self):
        """Save role assignments to NVS persistence."""
        if not self._nvs_persist_path:
            return

        data = {
            "role_assignments": self._role_assignments,
            "model_metadata": {k: asdict(v) for k, v in self._model_metadata.items()},
        }
        with open(self._nvs_persist_path, "w") as f:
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
    ) -> ModelInfo:
        """Register a model in the registry.

        Args:
            name: Model name
            model_type: Type of model
            data: Model binary data
            flash_offset: Offset in Flash
            role_id: Role ID (required for role heads)
            num_params: Number of parameters
            memory_footprint: SRAM footprint

        Returns:
            ModelInfo for the registered model
        """
        # Register in flash store
        stored = self._flash_store.register_model(
            name=name,
            model_type=model_type,
            data=data,
            flash_offset=flash_offset,
            role_id=role_id,
            num_params=num_params,
            memory_footprint=memory_footprint,
        )

        # Create model info
        info = ModelInfo(
            name=stored.name,
            model_type=stored.model_type.value,
            flash_offset=stored.flash_offset,
            size=stored.size,
            checksum=stored.checksum,
            last_modified=stored.last_modified,
            role_id=stored.role_id,
            num_params=stored.num_params,
            memory_footprint=stored.memory_footprint,
        )
        self._model_metadata[name] = info

        # If role head with role_id, update assignments
        if model_type == ModelType.ROLE_HEAD and role_id:
            self._role_assignments[role_id] = name

        self._save_nvs()
        logger.info(f"Registered model '{name}' of type {model_type.value}")

        return info

    def get_model(self, name: str) -> Optional[ModelInfo]:
        """Get model information by name.

        Args:
            name: Model name

        Returns:
            ModelInfo or None if not found
        """
        return self._model_metadata.get(name)

    def list_models(self, model_type: Optional[ModelType] = None) -> list[ModelInfo]:
        """List all registered models.

        Args:
            model_type: Filter by type (optional)

        Returns:
            List of ModelInfo
        """
        models = list(self._model_metadata.values())
        if model_type is not None:
            models = [m for m in models if m.model_type == model_type.value]
        return models

    def assign_role(self, role_id: str, model_name: str) -> bool:
        """Assign a role to a model.

        Args:
            role_id: Role identifier
            model_name: Model name to assign

        Returns:
            True if assignment successful, False otherwise
        """
        if model_name not in self._model_metadata:
            logger.error(f"Cannot assign: model '{model_name}' not registered")
            return False

        model = self._model_metadata[model_name]
        if model.model_type != ModelType.ROLE_HEAD.value:
            logger.error(f"Cannot assign: model '{model_name}' is not a role head")
            return False

        if model.role_id != role_id:
            logger.error(f"Cannot assign: model role_id mismatch")
            return False

        self._role_assignments[role_id] = model_name
        self._save_nvs()
        logger.info(f"Assigned role '{role_id}' to model '{model_name}'")
        return True

    def get_role_assignment(self, role_id: str) -> Optional[str]:
        """Get model name assigned to a role.

        Args:
            role_id: Role identifier

        Returns:
            Model name or None if not assigned
        """
        return self._role_assignments.get(role_id)

    def get_model_for_role(self, role_id: str) -> Optional[ModelInfo]:
        """Get the model assigned to a role.

        Args:
            role_id: Role identifier

        Returns:
            ModelInfo or None if no model assigned
        """
        model_name = self._role_assignments.get(role_id)
        if model_name:
            return self._model_metadata.get(model_name)
        return None

    def list_role_assignments(self) -> dict[str, str]:
        """Get all role assignments.

        Returns:
            Dictionary of role_id -> model_name
        """
        return self._role_assignments.copy()

    def get_total_storage_size(self) -> int:
        """Get total size of all registered models.

        Returns:
            Total bytes
        """
        return sum(m.size for m in self._model_metadata.values())

    def get_total_sram_footprint(self) -> int:
        """Get total SRAM footprint for all models.

        Returns:
            Total bytes
        """
        return sum(
            m.memory_footprint or 0 for m in self._model_metadata.values()
        )
