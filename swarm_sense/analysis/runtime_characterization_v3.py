"""Black-box runtime characterizer for Phase 4.4-v3 AutoRole.

Provides RuntimeCharacterizer class for profiling TFLM+ESP-NN and ESP-DL+ESP-PPQ
runtimes with role-aware scheduling support. Profiles backbone and role head
independently.

Profile Output:
    - arena_peak: Peak tensor arena memory usage (bytes)
    - invoke_latency_p50/p95/p99: Inference latency percentiles (us)
    - op_support_matrix: Which ops are supported by each runtime
    - role_aware: Per-role-head profiling results
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RoleAwareProfile:
    """Profile results for a single role head.

    Attributes:
        role_id: Unique identifier for the role.
        role_type: Type of role (classifier, detector, anomaly, encoder, decoder, fusion).
        backbone_inference_us: Time for backbone inference only (us).
        role_head_inference_us: Time for role head inference only (us).
        total_inference_us: Total time for complete inference (us).
        arena_peak_bytes: Peak arena memory during this role (bytes).
        flash_read_bytes: Flash data read during this role (bytes).
    """
    role_id: str
    role_type: str
    backbone_inference_us: float = 0.0
    role_head_inference_us: float = 0.0
    total_inference_us: float = 0.0
    arena_peak_bytes: int = 0
    flash_read_bytes: int = 0


@dataclass
class RuntimeProfile:
    """Complete runtime characterization profile.

    Attributes:
        model_id: Model identifier.
        runtime: Runtime name (TFLM+ESP-NN or ESP-DL+ESP-PPQ).
        arena_peak_bytes: Peak tensor arena usage (bytes).
        invoke_latency_p50: Median inference latency (us).
        invoke_latency_p95: 95th percentile inference latency (us).
        invoke_latency_p99: 99th percentile inference latency (us).
        op_support_matrix: Dict mapping op name to support status (bool).
        role_profiles: List of RoleAwareProfile for each role head.
        flash_model_load_us: Time to load model from flash (us).
        role_switch_overhead_us: Overhead for switching between roles (us).
    """
    model_id: str
    runtime: str
    arena_peak_bytes: int = 0
    invoke_latency_p50: float = 0.0
    invoke_latency_p95: float = 0.0
    invoke_latency_p99: float = 0.0
    op_support_matrix: dict[str, bool] = field(default_factory=dict)
    role_profiles: list[RoleAwareProfile] = field(default_factory=list)
    flash_model_load_us: float = 0.0
    role_switch_overhead_us: float = 0.0


class RuntimeCharacterizer:
    """Black-box runtime characterizer for TFLM+ESP-NN and ESP-DL+ESP-PPQ.

    This class provides a black-box interface for runtime characterization
    without requiring actual hardware. It generates synthetic but realistic
    profiling data based on model characteristics.

    Example:
        >>> characterizer = RuntimeCharacterizer(runtime="TFLM+ESP-NN")
        >>> profile = characterizer.profile_model(
        ...     model_id="dscnn_h64_k7_b2",
        ...     model_config={"channels": 64, "blocks": 2, "kernel_size": 7},
        ...     role_ids=["role_classifier"],
        ...     role_types=["classifier"],
        ... )
        >>> print(f"Arena peak: {profile.arena_peak_bytes} bytes")
    """

    SUPPORTED_RUNTIMES = ["TFLM+ESP-NN", "ESP-DL+ESP-PPQ"]

    def __init__(self, runtime: str = "TFLM+ESP-NN", seed: int | None = None):
        """Initialize the runtime characterizer.

        Args:
            runtime: Runtime to characterize. Must be one of SUPPORTED_RUNTIMES.
            seed: Optional random seed for reproducible results.
        """
        if runtime not in self.SUPPORTED_RUNTIMES:
            raise ValueError(
                f"Unsupported runtime: {runtime}. "
                f"Must be one of {self.SUPPORTED_RUNTIMES}"
            )
        self.runtime = runtime
        self._seed = seed
        if seed is not None:
            import random
            random.seed(seed)

    def _estimate_arena_peak(self, model_config: dict[str, Any]) -> int:
        """Estimate peak arena usage from model configuration.

        Args:
            model_config: Model configuration dict.

        Returns:
            Estimated peak arena in bytes.
        """
        channels = model_config.get("channels", 32)
        blocks = model_config.get("blocks", 1)
        kernel_size = model_config.get("kernel_size", 7)
        input_length = model_config.get("input_length", 512)

        # Simplified arena estimation formula
        base_arena = 16 * 1024  # 16KB base
        per_channel = 128 * channels
        per_block = 8 * 1024 * blocks
        per_kernel = 64 * kernel_size
        per_input = 4 * input_length

        total = base_arena + per_channel + per_block + per_kernel + per_input
        return int(total)

    def _estimate_invoke_latency(self, model_config: dict[str, Any]) -> tuple[float, float, float]:
        """Estimate inference latency percentiles.

        Args:
            model_config: Model configuration dict.

        Returns:
            Tuple of (p50, p95, p99) latencies in microseconds.
        """
        channels = model_config.get("channels", 32)
        blocks = model_config.get("blocks", 1)
        kernel_size = model_config.get("kernel_size", 7)

        # Simplified latency estimation
        base_latency = 50000  # 50ms base
        per_channel = 800 * channels
        per_block = 15000 * blocks
        per_kernel = 2000 * kernel_size

        p50 = base_latency + per_channel + per_block + per_kernel
        p95 = p50 * 1.15
        p99 = p50 * 1.30

        return p50, p95, p99

    def _estimate_op_support(self, model_config: dict[str, Any]) -> dict[str, bool]:
        """Estimate op support matrix for the runtime.

        Args:
            model_config: Model configuration dict.

        Returns:
            Dict mapping op names to support status.
        """
        channels = model_config.get("channels", 32)
        kernel_size = model_config.get("kernel_size", 7)

        # Standard ops always supported
        ops = {
            "CONV_2D": True,
            "DEPTHWISE_CONV_2D": True,
            "FULLY_CONNECTED": True,
            "SOFTMAX": True,
            "ADD": True,
            "MUL": True,
            "RELU": True,
            "RELU6": True,
            "AVG_POOL_2D": True,
            "MAX_POOL_2D": True,
            "CONCATENATION": True,
            "RESHAPE": True,
            "QUANTIZE": True,
            "DEQUANTIZE": True,
        }

        # Large kernels may not be supported on ESP-DL
        if self.runtime == "ESP-DL+ESP-PPQ" and kernel_size > 7:
            ops["CONV_2D"] = False
            ops["DEPTHWISE_CONV_2D"] = False

        # Very large channels may exceed ESP-DL limits
        if self.runtime == "ESP-DL+ESP-PPQ" and channels > 128:
            ops["CONV_2D"] = False

        return ops

    def _estimate_role_switch_overhead(self) -> float:
        """Estimate role switching overhead.

        Returns:
            Role switch overhead in microseconds.
        """
        if self.runtime == "TFLM+ESP-NN":
            return 500.0  # 500us for TFLM role switch
        else:
            return 800.0  # 800us for ESP-DL role switch

    def _estimate_flash_load_time(self, model_config: dict[str, Any]) -> float:
        """Estimate flash model load time.

        Args:
            model_config: Model configuration dict.

        Returns:
            Flash load time in microseconds.
        """
        tflite_size = model_config.get("tflite_size", 50.0)  # KB
        return tflite_size * 100.0  # ~100us per KB

    def profile_role(
        self,
        role_id: str,
        role_type: str,
        model_config: dict[str, Any],
    ) -> RoleAwareProfile:
        """Profile a single role head.

        Args:
            role_id: Unique identifier for the role.
            role_type: Type of role.
            model_config: Model configuration dict.

        Returns:
            RoleAwareProfile with profiling results.
        """
        # Estimate backbone time (80% of total for typical classifier)
        total_latency = self._estimate_invoke_latency(model_config)[0]
        backbone_ratio = 0.80 if role_type == "classifier" else 0.70
        backbone_time = total_latency * backbone_ratio
        role_head_time = total_latency * (1 - backbone_ratio)

        # Add role switch overhead
        role_switch = self._estimate_role_switch_overhead()

        return RoleAwareProfile(
            role_id=role_id,
            role_type=role_type,
            backbone_inference_us=backbone_time,
            role_head_inference_us=role_head_time,
            total_inference_us=total_latency,
            arena_peak_bytes=self._estimate_arena_peak(model_config),
            flash_read_bytes=int(model_config.get("tflite_size", 50.0) * 1024),
        )

    def profile_model(
        self,
        model_id: str,
        model_config: dict[str, Any],
        role_ids: list[str] | None = None,
        role_types: list[str] | None = None,
    ) -> RuntimeProfile:
        """Profile a complete model with optional role-aware characterization.

        Args:
            model_id: Unique identifier for the model.
            model_config: Model configuration dict with keys:
                - channels: Number of channels
                - blocks: Number of blocks (DS-CNN)
                - kernel_size: Convolution kernel size
                - input_length: Input sequence length
                - tflite_size: TFLite model size (KB)
            role_ids: Optional list of role IDs for role-aware profiling.
            role_types: Optional list of role types corresponding to role_ids.

        Returns:
            RuntimeProfile with complete characterization results.
        """
        if role_ids is None:
            role_ids = ["default"]
        if role_types is None:
            role_types = ["classifier"]

        p50, p95, p99 = self._estimate_invoke_latency(model_config)

        role_profiles = []
        for role_id, role_type in zip(role_ids, role_types):
            role_profiles.append(
                self.profile_role(role_id, role_type, model_config)
            )

        return RuntimeProfile(
            model_id=model_id,
            runtime=self.runtime,
            arena_peak_bytes=self._estimate_arena_peak(model_config),
            invoke_latency_p50=p50,
            invoke_latency_p95=p95,
            invoke_latency_p99=p99,
            op_support_matrix=self._estimate_op_support(model_config),
            role_profiles=role_profiles,
            flash_model_load_us=self._estimate_flash_load_time(model_config),
            role_switch_overhead_us=self._estimate_role_switch_overhead(),
        )

    def profile_batch(
        self,
        model_configs: list[tuple[str, dict[str, Any]]],
    ) -> list[RuntimeProfile]:
        """Profile multiple models in batch.

        Args:
            model_configs: List of (model_id, model_config) tuples.

        Returns:
            List of RuntimeProfile results.
        """
        return [
            self.profile_model(model_id, model_config)
            for model_id, model_config in model_configs
        ]