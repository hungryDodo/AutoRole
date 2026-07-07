"""Memory budget constraints for ESP32-S3 deployment (AutoRole Phase 4.4-v3).

This module defines the memory budget constraints for the ESP32-S3 platform
and provides utilities to check if model configurations fit within the budgets.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any
import math


# ESP32-S3 Memory Constraints
ESP32S3_DRAM = 284 * 1024  # 284 KB internal DRAM
ESP32S3_FLASH_MODEL_MAX = 1 * 1024 * 1024  # 1 MB per model in Flash
ESP32S3_PSRAM = 0  # No PSRAM available in current configuration


@dataclass
class MemoryBudget:
    """Memory budget constraints for embedded deployment.

    Attributes:
        dram_kb: Internal DRAM budget in KB (default 284 KB for ESP32-S3)
        flash_model_kb: Flash model size budget in KB (default 1024 KB = 1 MB)
        psram_kb: External PSRAM budget in KB (default 0, not used)
        arena_kb: Activation/working memory budget in KB
        binary_kb: Binary size budget in KB
    """

    dram_kb: float = ESP32S3_DRAM / 1024  # 284 KB
    flash_model_kb: float = ESP32S3_FLASH_MODEL_MAX / 1024  # 1024 KB
    psram_kb: float = 0.0
    arena_kb: float = 64.0  # Working memory for activations
    binary_kb: float = 256.0  # Code + static data budget

    def check_fit(
        self,
        model_config: Dict[str, Any],
        estimated_params: int,
        estimated_flash: int,
        estimated_arena: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Check if a model configuration fits within the memory budgets.

        Args:
            model_config: Model configuration dictionary (must include dtype)
            estimated_params: Estimated parameter count in bytes
            estimated_flash: Estimated flash size in bytes
            estimated_arena: Estimated arena (activation) memory in bytes

        Returns:
            Dictionary with fit results:
                - fits_dram: bool, True if fits in DRAM
                - fits_flash: bool, True if fits in Flash
                - fits_psram: bool, True if fits in PSRAM (always True since unused)
                - dram_usage_kb: float, DRAM usage in KB
                - flash_usage_kb: float, Flash usage in KB
                - arena_usage_kb: float, Arena usage in KB (or estimated)
                - margin_dram_kb: float, Margin below DRAM budget
                - margin_flash_kb: float, Margin below Flash budget
        """
        # Estimate arena based on model if not provided
        if estimated_arena is None:
            estimated_arena = self._estimate_arena(model_config)

        # Calculate usage in KB
        dram_usage_kb = estimated_params / 1024.0
        flash_usage_kb = estimated_flash / 1024.0
        arena_usage_kb = estimated_arena / 1024.0

        # Check fit
        fits_dram = dram_usage_kb <= self.dram_kb
        fits_flash = flash_usage_kb <= self.flash_model_kb
        fits_psram = True  # PSRAM not used

        # Calculate margins
        margin_dram_kb = self.dram_kb - dram_usage_kb
        margin_flash_kb = self.flash_model_kb - flash_usage_kb

        return {
            "fits_dram": fits_dram,
            "fits_flash": fits_flash,
            "fits_psram": fits_psram,
            "fits": fits_dram and fits_flash and fits_psram,
            "dram_usage_kb": dram_usage_kb,
            "flash_usage_kb": flash_usage_kb,
            "arena_usage_kb": arena_usage_kb,
            "margin_dram_kb": margin_dram_kb,
            "margin_flash_kb": margin_flash_kb,
            "model_id": model_config.get("model_id", "unknown"),
        }

    def _estimate_arena(self, model_config: Dict[str, Any], input_timesteps=100, input_channels=27) -> int:
        """Estimate arena (activation) memory from model config.

        Args:
            model_config: Model configuration dictionary.
            input_timesteps: Number of timesteps in input window (default: 100 for PAMAP2)
            input_channels: Number of input channels (default: 27 for PAMAP2)

        Returns:
            Estimated arena memory in bytes.
        """
        # Base arena for input buffer
        arena = input_timesteps * input_channels * 4  # timesteps * channels * fp32 bytes

        # Add per-layer activation estimates
        if model_config.get("head_type") == "identity":
            pass  # No additional activation memory
        elif model_config.get("head_type") == "cnn1d":
            # Conv1D activations: feature maps * channels * window
            head_channels = model_config.get("head_channels", 16)
            arena += input_timesteps * head_channels * 4  # intermediate activations
        elif model_config.get("head_type") == "dscnn":
            # DS-CNN: depthwise and pointwise activations
            head_channels = model_config.get("head_channels", 16)
            arena += input_timesteps * head_channels * 4 * 2  # two stage activations

        return arena

    def can_fit(
        self,
        model_config: Dict[str, Any],
        estimated_params: int,
        estimated_flash: int,
        estimated_arena: Optional[int] = None,
    ) -> bool:
        """Quick check if model fits within budgets.

        Args:
            model_config: Model configuration dictionary
            estimated_params: Estimated parameter count in bytes
            estimated_flash: Estimated flash size in bytes
            estimated_arena: Estimated arena memory in bytes

        Returns:
            True if model fits within all budgets.
        """
        result = self.check_fit(model_config, estimated_params, estimated_flash, estimated_arena)
        return result["fits"]

    def budget_utilization(
        self,
        estimated_params: int,
        estimated_flash: int,
    ) -> Dict[str, float]:
        """Calculate budget utilization percentages.

        Args:
            estimated_params: Estimated parameter count in bytes
            estimated_flash: Estimated flash size in bytes

        Returns:
            Dictionary with utilization percentages.
        """
        dram_util = (estimated_params / 1024.0) / self.dram_kb * 100
        flash_util = (estimated_flash / 1024.0) / self.flash_model_kb * 100

        return {
            "dram_util_percent": dram_util,
            "flash_util_percent": flash_util,
        }

    @classmethod
    def esp32s3_default(cls) -> "MemoryBudget":
        """Get default ESP32-S3 memory budget.

        Returns:
            MemoryBudget configured for ESP32-S3.
        """
        return cls(
            dram_kb=284.0,
            flash_model_kb=1024.0,
            psram_kb=0.0,
            arena_kb=64.0,
            binary_kb=256.0,
        )

    @classmethod
    def relaxed(cls) -> "MemoryBudget":
        """Get relaxed memory budget for server-side exploration.

        Returns:
            MemoryBudget with generous limits for server training.
        """
        return cls(
            dram_kb=8192.0,  # 8 GB
            flash_model_kb=10240.0,  # 10 GB
            psram_kb=0.0,
            arena_kb=1024.0,  # 1 GB
            binary_kb=10240.0,
        )


def check_model_fit(
    config: Dict[str, Any],
    budget: Optional[MemoryBudget] = None,
) -> Dict[str, Any]:
    """Convenience function to check if a model config fits in memory budget.

    Args:
        config: Model configuration dictionary (from RoleHeadConfig.to_dict())
        budget: Memory budget to check against (default: ESP32-S3)

    Returns:
        Fit check results dictionary.
    """
    from .role_head_search import estimate_role_head_params, estimate_flash_size

    if budget is None:
        budget = MemoryBudget.esp32s3_default()

    params = estimate_role_head_params(
        type("Config", (), config)()
    ) if isinstance(config, dict) else estimate_role_head_params(config)

    flash = estimate_flash_size(
        type("Config", (), config)()
    ) if isinstance(config, dict) else estimate_flash_size(config)

    return budget.check_fit(config, params, flash)


if __name__ == "__main__":
    # Quick sanity check
    budget = MemoryBudget.esp32s3_default()
    print(f"ESP32-S3 Budget: DRAM={budget.dram_kb}KB, Flash={budget.flash_model_kb}KB")

    from role_head_search import RoleHeadSearchSpace

    space = RoleHeadSearchSpace()
    for config in space.enumerate():
        result = budget.check_fit(
            config.to_dict(),
            estimate_role_head_params(config),
            estimate_flash_size(config),
        )
        status = "OK" if result["fits"] else "FAIL"
        print(f"  {config.model_id}: {status} (DRAM={result['dram_usage_kb']:.1f}KB, Flash={result['flash_usage_kb']:.1f}KB)")
