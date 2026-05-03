import torch
import torch.nn as nn

from .backbone import SharedBackbone
from .role_head import RoleHead


class AutoRoleMoE(nn.Module):
    """Mixture-of-Experts style multi-roleHAR system.

    A single shared backbone feeds into multiple role-specific classification
    heads. At inference, the active role is selected and its head is used.

    Role Registry (predefined for PAMAP2 + CWRU benchmarks):
        general     → 12 classes, pamap2  (generic mixed-position model)
        loc_wrist   → 12 classes, pamap2
        loc_chest   → 12 classes, pamap2
        loc_ankle   → 12 classes, pamap2
        fault_de    →  4 classes, cwru
        fault_fe    →  4 classes, cwru
        relay       →  0 classes, none    (placeholder / future)

    Usage:
        model = AutoRoleMoE(SharedBackbone())
        model.set_role('loc_wrist')
        probs, confidence = model(sensor_input)
    """

    ROLE_REGISTRY = {
        'general':   {'classes': 12, 'dataset': 'pamap2'},
        'loc_wrist': {'classes': 12, 'dataset': 'pamap2'},
        'loc_chest': {'classes': 12, 'dataset': 'pamap2'},
        'loc_ankle': {'classes': 12, 'dataset': 'pamap2'},
        'fault_de':  {'classes':  4, 'dataset': 'cwru'},
        'fault_fe':  {'classes':  4, 'dataset': 'cwru'},
        'relay':     {'classes':  0, 'dataset': 'none'},
    }

    def __init__(
        self,
        backbone: SharedBackbone,
        roles: list = None,
        active_role: str = 'general',
    ):
        super().__init__()
        self.backbone = backbone
        self.active_role = active_role

        if roles is None:
            roles = list(self.ROLE_REGISTRY.keys())

        self.heads = nn.ModuleDict({
            r: RoleHead(backbone.feature_dim, self.ROLE_REGISTRY[r]['classes'], r)
            for r in roles
        })

    def set_role(self, role_name: str) -> None:
        """Switch the active role at runtime."""
        assert role_name in self.heads, f"Unknown role: {role_name}"
        self.active_role = role_name

    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-role forward pass.

        Args:
            x: Input sensor tensor, shape [B, T, C].

        Returns:
            probs: Class probability tensor, shape [B, num_classes].
            confidence: Max-probability confidence per sample, shape [B].
        """
        features = self.backbone(x)
        logits = self.heads[self.active_role](features)
        probs = torch.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1).values
        return probs, confidence

    def forward_all_roles(
        self,
        x: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Collect logits from all heads (for analysis / routing).

        Args:
            x: Input sensor tensor, shape [B, T, C].

        Returns:
            Dict mapping role_name → probs tensor [B, num_classes].
        """
        features = self.backbone(x)
        return {
            r: torch.softmax(self.heads[r](features), dim=-1)
            for r in self.heads
        }