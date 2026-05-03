import torch
import torch.nn as nn


class RoleHead(nn.Module):
    """Role-specific classification head for AutoRole MoE.

    Each role (body position, fault type, relay) has its own lightweight
    linear head that shares the backbone features.

    Args:
        feature_dim: Dimensionality of backbone feature vectors.
        num_classes: Number of output classes for this role.
        role_name: Human-readable name for this role (default "general").
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        role_name: str = "general",
    ):
        super().__init__()
        self.role_name = role_name
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply role-specific classification.

        Args:
            features: Feature tensor from backbone, shape [B, feature_dim].

        Returns:
            Logits tensor of shape [B, num_classes].
        """
        return self.fc(features)