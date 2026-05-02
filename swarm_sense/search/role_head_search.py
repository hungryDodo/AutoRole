"""Search space for perception role heads (AutoRole Phase 4.4-v3).

This module defines the search space for role head architectures that are
evaluated after a fixed backbone. The backbone is shared/not searched in
this phase.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum

# Role head search dimensions
BACKBONE_CHANNELS = [8, 16, 32, 64]
BACKBONE_DEPTH = [2, 3, 4]
HEAD_TYPE = ["cnn1d", "dscnn", "identity"]
HEAD_CHANNELS = [8, 16, 32]


class HeadType(Enum):
    """Enumeration of role head types."""
    CNN1D = "cnn1d"
    DSCNN = "dscnn"
    IDENTITY = "identity"


@dataclass
class RoleHeadConfig:
    """Configuration for a perception role head.

    The role head takes backbone features and produces role-specific
    embeddings for consensus routing.
    """

    # Backbone configuration (fixed for current phase, not searched)
    backbone_channels: int = 32
    backbone_depth: int = 3

    # Head configuration (searched)
    head_type: str = "cnn1d"
    head_channels: int = 16

    # Input/output dimensions
    input_features: int = 64  # Backbone output features
    num_roles: int = 6  # Number of perception roles
    embedding_dim: int = 32  # Role embedding dimension

    # Data type for inference
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        """Generate unique model identifier."""
        return (
            f"rolehead_bc{self.backbone_channels}_bd{self.backbone_depth}"
            f"_ht{self.head_type}_hc{self.head_channels}_{self.dtype}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "backbone_channels": self.backbone_channels,
            "backbone_depth": self.backbone_depth,
            "head_type": self.head_type,
            "head_channels": self.head_channels,
            "input_features": self.input_features,
            "num_roles": self.num_roles,
            "embedding_dim": self.embedding_dim,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RoleHeadConfig":
        """Deserialize from dictionary."""
        return cls(
            backbone_channels=d.get("backbone_channels", 32),
            backbone_depth=d.get("backbone_depth", 3),
            head_type=d.get("head_type", "cnn1d"),
            head_channels=d.get("head_channels", 16),
            input_features=d.get("input_features", 64),
            num_roles=d.get("num_roles", 6),
            embedding_dim=d.get("embedding_dim", 32),
            dtype=d.get("dtype", "int8"),
        )


class RoleHeadSearchSpace:
    """Search space for perception role heads.

    The search space consists of:
    - backbone_channels: Number of channels in the shared backbone
    - backbone_depth: Number of blocks in the shared backbone
    - head_type: Type of head architecture (cnn1d, dscnn, identity)
    - head_channels: Number of channels in the head

    The backbone is FIXED in this phase (not searched) to reduce search space
    and focus on head optimization. Only head_* dimensions are searched.
    """

    def __init__(
        self,
        backbone_channels: int = 32,
        backbone_depth: int = 3,
        head_types: Optional[List[str]] = None,
        head_channels: Optional[List[int]] = None,
    ):
        """Initialize the search space.

        Args:
            backbone_channels: Fixed backbone channel count (default 32)
            backbone_depth: Fixed backbone depth (default 3)
            head_types: List of head types to search (default: all)
            head_channels: List of head channels to search (default: all)
        """
        self.backbone_channels = backbone_channels
        self.backbone_depth = backbone_depth

        self.head_types = head_types if head_types is not None else HEAD_TYPE
        self.head_channels = head_channels if head_channels is not None else HEAD_CHANNELS

    def enumerate(self) -> List[RoleHeadConfig]:
        """Enumerate all candidates in the search space.

        Returns:
            List of RoleHeadConfig candidates.
        """
        candidates = []
        for head_type in self.head_types:
            for head_channels in self.head_channels:
                candidates.append(
                    RoleHeadConfig(
                        backbone_channels=self.backbone_channels,
                        backbone_depth=self.backbone_depth,
                        head_type=head_type,
                        head_channels=head_channels,
                    )
                )
        return candidates

    def __len__(self) -> int:
        """Return the number of candidates in the search space."""
        return len(self.head_types) * len(self.head_channels)

    def sample_random(self, rng=None) -> RoleHeadConfig:
        """Sample a random candidate from the search space.

        Args:
            rng: Optional random number generator.

        Returns:
            A randomly sampled RoleHeadConfig.
        """
        import random
        if rng is not None:
            choice = rng.choice
        else:
            choice = random.choice

        return RoleHeadConfig(
            backbone_channels=self.backbone_channels,
            backbone_depth=self.backbone_depth,
            head_type=choice(self.head_types),
            head_channels=choice(self.head_channels),
        )

    @property
    def total_candidates(self) -> int:
        """Return the total number of candidates."""
        return len(self)


def estimate_role_head_params(config: RoleHeadConfig) -> int:
    """Estimate the number of parameters in a role head.

    Args:
        config: Role head configuration.

    Returns:
        Estimated parameter count in bytes.
    """
    # Backbone parameters (fixed, not counted as search variables but needed for size)
    # Conv1D: out_ch * (in_ch * kernel + 1) per block
    in_ch = config.input_features  # Backbone input
    backbone_params = 0
    for _ in range(config.backbone_depth):
        backbone_params += config.backbone_channels * (in_ch * 3 + 1)
        in_ch = config.backbone_channels
    backbone_params += config.backbone_channels * config.input_features  # Project input

    # Head parameters based on type
    if config.head_type == "identity":
        head_params = 0
    elif config.head_type == "cnn1d":
        # CNN1D head: Conv1D blocks
        in_ch = config.backbone_channels
        head_params = 0
        for _ in range(2):  # 2 conv blocks
            head_params += config.head_channels * (in_ch * 3 + 1)
            in_ch = config.head_channels
        head_params += config.head_channels * config.embedding_dim  # Output projection
    elif config.head_type == "dscnn":
        # DS-CNN head: depthwise + pointwise blocks
        in_ch = config.backbone_channels
        head_params = 0
        for _ in range(2):  # 2 DSConv blocks
            head_params += in_ch * 3 + in_ch  # depthwise
            head_params += in_ch * config.head_channels + config.head_channels  # pointwise
            in_ch = config.head_channels
        head_params += config.head_channels * config.embedding_dim  # Output projection
    else:
        head_params = 0

    return backbone_params + head_params


def estimate_flash_size(config: RoleHeadConfig) -> int:
    """Estimate the flash size needed for a role head model.

    This estimates the compiled model size including weights, not just parameters.

    Args:
        config: Role head configuration.

    Returns:
        Estimated flash size in bytes.
    """
    params = estimate_role_head_params(config)

    # int8 models have smaller flash footprint (quantized weights)
    if config.dtype == "int8":
        return int(params * 0.5) + 1024  # Add overhead for int8 quantized model
    else:
        return int(params * 1.2) + 2048  # fp32 has larger model size with overhead


if __name__ == "__main__":
    # Quick sanity check
    space = RoleHeadSearchSpace()
    print(f"Search space size: {len(space)}")
    for config in space.enumerate():
        params = estimate_role_head_params(config)
        flash = estimate_flash_size(config)
        print(f"  {config.model_id}: params={params}, flash={flash} bytes")
