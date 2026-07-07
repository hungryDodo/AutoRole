import torch
import torch.nn as nn


class SharedBackbone(nn.Module):
    """Shared convolutional backbone for AutoRole MoE.

    Processes sensor data from any body position and produces a fixed-size
    feature vector used by all role-specific heads.

    Architecture:
        Block 0: Conv1d → BN → ReLU → MaxPool1d
        Block 1: Conv1d → BN → ReLU
        GAP: AdaptiveAvgPool1d → squeeze(-1)

    Args:
        in_channels: Number of input sensor channels (default 27 for PAMAP2).
        block0_channels: Output channels for block 0 (default 16).
        block1_channels: Output channels for block 1 (default 32).
        kernel_size: Convolution kernel size (default 9).
        stride0: Stride for block 0 conv (default 2).
        pool_after_block0: Whether to apply MaxPool1d after block 0 (default True).
    """

    def __init__(
        self,
        in_channels: int = 27,
        block0_channels: int = 16,
        block1_channels: int = 32,
        kernel_size: int = 9,
        stride0: int = 2,
        pool_after_block0: bool = True,
    ):
        super().__init__()

        self.block0 = nn.Sequential(
            nn.Conv1d(
                in_channels,
                block0_channels,
                kernel_size,
                stride=stride0,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(block0_channels),
            nn.ReLU(),
            nn.MaxPool1d(2) if pool_after_block0 else nn.Identity(),
        )

        self.block1 = nn.Sequential(
            nn.Conv1d(
                block0_channels,
                block1_channels,
                kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(block1_channels),
            nn.ReLU(),
        )

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.feature_dim = block1_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape [B, T, C] where B=batch, T=time, C=channels.

        Returns:
            Feature tensor of shape [B, feature_dim].
        """
        # [B, T, C] → [B, C, T]
        x = x.permute(0, 2, 1)
        x = self.block0(x)
        x = self.block1(x)
        x = self.gap(x).squeeze(-1)
        return x