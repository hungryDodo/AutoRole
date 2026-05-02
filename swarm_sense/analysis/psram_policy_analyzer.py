"""
PSRAM Policy Analyzer for AutoRole v3

Analyzes PSRAM usage for role-aware hot/cold memory layout.
Estimates PSRAM requirements and suggests partition sizes.

Phase 4.4-v3: Role-aware hot/cold split for PERCEPTION_HAR,
              PERCEPTION_CWRU, and PERCEPTION_FUSION roles.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum


class ArenaLocation(Enum):
    INTERNAL = "internal"  # SRAM - fast, limited
    PSRAM = "psram"        # External PSRAM - slower, large
    FLASH = "flash"        # Flash - slowest, persistent


class RoleID(Enum):
    INVALID = 0
    PERCEPTION_HAR = 1      # Human Activity Recognition
    PERCEPTION_CWRU = 2     # CWRU bearing fault detection
    PERCEPTION_FUSION = 3  # Multi-sensor fusion
    ROUTER = 100           # Routing role (always hot)
    HOT_EXPERT = 101       # Hot expert model
    COLD_EXPERT = 102      # Cold expert model

    @classmethod
    def perception_roles(cls):
        return [cls.PERCEPTION_HAR, cls.PERCEPTION_CWRU, cls.PERCEPTION_FUSION]


@dataclass
class BufferConfig:
    """Buffer configuration for a role."""
    role_id: RoleID
    hot_size: int = 8192       # SRAM bytes
    cold_size: int = 16384     # PSRAM bytes
    is_active: bool = False


@dataclass
class PSRAMUsage:
    """PSRAM usage statistics."""
    role_id: RoleID
    buffer_type: str
    location: ArenaLocation
    size: int


@dataclass
class PSRAMPPartition:
    """PSRAM partition suggestion."""
    name: str
    size: int
    offset: int
    usage: str


@dataclass
class PSRAMAnalysisResult:
    """Result of PSRAM usage analysis."""
    total_psram_required: int
    total_sram_required: int
    psram_per_role: Dict[RoleID, int]
    hot_buffers: List[PSRAMUsage]
    cold_buffers: List[PSRAMUsage]
    suggested_partitions: List[PSRAMPPartition]
    sram_budget: int = 0
    psram_budget: int = 0


# Default buffer sizes per role (bytes)
DEFAULT_HOT_BUDGET_PER_ROLE = 8192
DEFAULT_COLD_BUDGET_PER_ROLE = 16384
DEFAULT_ARENA_SIZE = 32768

# PSRAM available on ESP32-S3 (8MB)
ESP32S3_PSRAM_SIZE = 8 * 1024 * 1024

# SRAM available on ESP32-S3 (~284KB user accessible)
ESP32S3_SRAM_SIZE = 284 * 1024


class PSRAMPolicyAnalyzer:
    """
    Analyzer for PSRAM policy in AutoRole v3.

    Analyzes role configurations and estimates PSRAM/SRAM usage
    for the hot/cold split policy.
    """

    def __init__(self,
                 hot_budget_per_role: int = DEFAULT_HOT_BUDGET_PER_ROLE,
                 cold_budget_per_role: int = DEFAULT_COLD_BUDGET_PER_ROLE,
                 default_arena_size: int = DEFAULT_ARENA_SIZE):
        """
        Initialize analyzer with buffer budgets.

        Args:
            hot_budget_per_role: Default SRAM (hot) budget per role
            cold_budget_per_role: Default PSRAM (cold) budget per role
            default_arena_size: Default tensor arena size
        """
        self.hot_budget_per_role = hot_budget_per_role
        self.cold_budget_per_role = cold_budget_per_role
        self.default_arena_size = default_arena_size

    def analyze_psram_usage(self, role_configs: List[BufferConfig]) -> PSRAMAnalysisResult:
        """
        Analyze PSRAM usage for given role configurations.

        Args:
            role_configs: List of role buffer configurations

        Returns:
            PSRAMAnalysisResult with usage breakdown
        """
        hot_buffers = []
        cold_buffers = []
        psram_per_role = {}
        total_psram = 0
        total_sram = 0

        for config in role_configs:
            if config.role_id not in RoleID.perception_roles():
                continue

            role_idx = config.role_id.value - 1

            if config.is_active:
                # Active role head -> hot (SRAM)
                hot_buffers.append(PSRAMUsage(
                    role_id=config.role_id,
                    buffer_type="role_head_active",
                    location=ArenaLocation.INTERNAL,
                    size=config.hot_size
                ))
                total_sram += config.hot_size

                # Tensor arena location depends on policy
                # For simplicity, assume arena in PSRAM for cold buffers
                cold_buffers.append(PSRAMUsage(
                    role_id=config.role_id,
                    buffer_type="tensor_arena",
                    location=ArenaLocation.PSRAM,
                    size=self.default_arena_size
                ))
                total_psram += self.default_arena_size
            else:
                # Inactive role head -> cold (PSRAM)
                cold_buffers.append(PSRAMUsage(
                    role_id=config.role_id,
                    buffer_type="role_head_inactive",
                    location=ArenaLocation.PSRAM,
                    size=config.cold_size
                ))
                total_psram += config.cold_size

            psram_per_role[config.role_id] = (
                self.default_arena_size +
                (config.hot_size if config.is_active else config.cold_size)
            )

        # Add profiling and fallback buffers (always cold)
        cold_buffers.append(PSRAMUsage(
            role_id=RoleID.INVALID,
            buffer_type="profiling",
            location=ArenaLocation.PSRAM,
            size=4096
        ))
        total_psram += 4096

        cold_buffers.append(PSRAMUsage(
            role_id=RoleID.INVALID,
            buffer_type="fallback",
            location=ArenaLocation.PSRAM,
            size=8192
        ))
        total_psram += 8192

        # Suggest partitions
        partitions = self.suggest_psram_partition(total_psram)

        return PSRAMAnalysisResult(
            total_psram_required=total_psram,
            total_sram_required=total_sram,
            psram_per_role=psram_per_role,
            hot_buffers=hot_buffers,
            cold_buffers=cold_buffers,
            suggested_partitions=partitions,
            sram_budget=ESP32S3_SRAM_SIZE,
            psram_budget=ESP32S3_PSRAM_SIZE
        )

    def suggest_psram_partition(self, required_psram: int = None) -> List[PSRAMPPartition]:
        """
        Suggest PSRAM partition sizes based on requirements.

        Args:
            required_psram: Total required PSRAM bytes (optional)

        Returns:
            List of partition suggestions
        """
        if required_psram is None:
            # Estimate based on default configs
            required_psram = (
                3 * self.cold_budget_per_role +  # 3 inactive role heads
                3 * self.default_arena_size +    # arena per role
                4096 + 8192                     # profiling + fallback
            )

        partitions = []

        # Tensor arena partition
        partitions.append(PSRAMPPartition(
            name="tensor_arena",
            size=self.default_arena_size * 3,  # Space for 3 role arenas
            offset=0,
            usage="Model inference tensor arenas"
        ))

        # Role heads partition (cold)
        partitions.append(PSRAMPPartition(
            name="role_heads_cold",
            size=self.cold_budget_per_role * 3,
            offset=partitions[-1].size,
            usage="Inactive role head weights (PSRAM)"
        ))

        # Profiling buffer
        partitions.append(PSRAMPPartition(
            name="profiling",
            size=4096,
            offset=partitions[-1].offset + partitions[-1].size,
            usage="Profiling data (cold)"
        ))

        # Fallback buffer
        partitions.append(PSRAMPPartition(
            name="fallback",
            size=8192,
            offset=partitions[-1].offset + partitions[-1].size,
            usage="OOM fallback buffer"
        ))

        # System reserve (10%)
        total_estimated = sum(p.size for p in partitions)
        reserve = int(total_estimated * 0.1)
        partitions.append(PSRAMPPartition(
            name="system_reserve",
            size=reserve,
            offset=partitions[-1].offset + partitions[-1].size,
            usage="System allocation reserve"
        ))

        return partitions

    def get_memory_layout(self, active_role: RoleID) -> Dict[str, ArenaLocation]:
        """
        Get expected memory layout for a given active role.

        Args:
            active_role: The currently active perception role

        Returns:
            Dict mapping buffer types to their locations
        """
        layout = {
            "tensor_arena": ArenaLocation.PSRAM,
            "router_metadata": ArenaLocation.INTERNAL,
            "esp_now_buffers": ArenaLocation.INTERNAL,
            "profiling_data": ArenaLocation.PSRAM,
            "fallback_buffer": ArenaLocation.PSRAM,
        }

        for role in RoleID.perception_roles():
            buffer_name = f"role_head_{role.name.lower()}"
            if role == active_role:
                layout[buffer_name] = ArenaLocation.INTERNAL
            else:
                layout[buffer_name] = ArenaLocation.PSRAM

        return layout

    def estimate_role_head_size(self, role_id: RoleID) -> Dict[str, int]:
        """
        Estimate role head weight sizes.

        Args:
            role_id: Role to estimate

        Returns:
            Dict with hot_size and cold_size estimates
        """
        return {
            "hot_size": self.hot_budget_per_role,
            "cold_size": self.cold_budget_per_role
        }


def create_default_role_configs() -> List[BufferConfig]:
    """Create default role configurations."""
    return [
        BufferConfig(role_id=RoleID.PERCEPTION_HAR,
                    hot_size=DEFAULT_HOT_BUDGET_PER_ROLE,
                    cold_size=DEFAULT_COLD_BUDGET_PER_ROLE,
                    is_active=True),  # HAR is active by default
        BufferConfig(role_id=RoleID.PERCEPTION_CWRU,
                    hot_size=DEFAULT_HOT_BUDGET_PER_ROLE,
                    cold_size=DEFAULT_COLD_BUDGET_PER_ROLE,
                    is_active=False),
        BufferConfig(role_id=RoleID.PERCEPTION_FUSION,
                    hot_size=DEFAULT_HOT_BUDGET_PER_ROLE,
                    cold_size=DEFAULT_COLD_BUDGET_PER_ROLE,
                    is_active=False),
    ]


def analyze_psram_usage(role_configs: List[BufferConfig] = None) -> PSRAMAnalysisResult:
    """
    Convenience function to analyze PSRAM usage.

    Args:
        role_configs: Optional list of role configs, uses defaults if None

    Returns:
        PSRAMAnalysisResult with usage breakdown
    """
    if role_configs is None:
        role_configs = create_default_role_configs()

    analyzer = PSRAMPolicyAnalyzer()
    return analyzer.analyze_psram_usage(role_configs)


def suggest_psram_partition(required_psram: int = None) -> List[PSRAMPPartition]:
    """
    Convenience function to suggest PSRAM partitions.

    Args:
        required_psram: Optional total required PSRAM

    Returns:
        List of partition suggestions
    """
    analyzer = PSRAMPolicyAnalyzer()
    return analyzer.suggest_psram_partition(required_psram)


if __name__ == "__main__":
    # Demo usage
    print("AutoRole v3 PSRAM Policy Analyzer")
    print("=" * 50)

    configs = create_default_role_configs()
    print("\nRole Configurations:")
    for cfg in configs:
        print(f"  {cfg.role_id.name}: hot={cfg.hot_size}, cold={cfg.cold_size}, active={cfg.is_active}")

    print("\nAnalyzing PSRAM usage...")
    result = analyze_psram_usage(configs)

    print(f"\nResults:")
    print(f"  Total PSRAM required: {result.total_psram_required} bytes")
    print(f"  Total SRAM required: {result.total_sram_required} bytes")
    print(f"  PSRAM budget: {result.psram_budget} bytes ({result.psram_budget / 1024 / 1024:.1f} MB)")
    print(f"  SRAM budget: {result.sram_budget} bytes ({result.sram_budget / 1024:.1f} KB)")

    print(f"\nSuggested Partitions:")
    total = 0
    for p in result.suggested_partitions:
        print(f"  {p.name}: {p.size} bytes ({p.size / 1024:.1f} KB) - {p.usage}")
        total += p.size
    print(f"  Total: {total} bytes ({total / 1024:.1f} KB)")

    print(f"\nMemory Layout (with {configs[0].role_id.name} active):")
    layout = PSRAMPolicyAnalyzer().get_memory_layout(configs[0].role_id)
    for buffer_type, location in layout.items():
        print(f"  {buffer_type}: {location.value}")
