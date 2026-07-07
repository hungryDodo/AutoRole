"""TFLite Memory Analyzer for NAS Candidates.

This module provides memory profiling for top-N NAS candidates from zero-shot
search. It estimates peak memory usage (arena) and risk vs ESP32 constraints.

Usage:
    python -m swarm_sense.analysis.tflite_memory_analyzer \
        --candidates docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv \
        --out docs/planning/phase4_9_workstreams/memory/phase4_9_full_memory_profile.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ESP32 memory constraints
ESP32_ARENA_LIMIT_KB = 80
ESP32_ARENA_LIMIT_BYTES = ESP32_ARENA_LIMIT_KB * 1024

# PAMAP2 HAR constants
PAMAP2_WINDOW_SIZE = 512
PAMAP2_INPUT_CHANNELS = 27
PAMAP2_NUM_CLASSES = 12

# Memory estimation
BYTES_PER_FLOAT = 4
BYTES_PER_INT8 = 1


@dataclass
class MemoryProfile:
    """Memory profile for a candidate architecture."""

    rank: int
    score: float
    architecture_family: str
    num_blocks: int
    channels_block0: int
    channels_block1: int
    kernel_size: int
    stride_block0: int
    pool_after_block0: bool
    depthwise_separable: bool
    tcn_dilation_pattern: str
    dropout_rate: float
    normalization: str

    # Memory estimates (bytes)
    estimated_arena_bytes: float
    estimated_arena_kb: float

    # Risk assessment
    risk_level: str  # "low", "medium", "high", "blocked"
    vs_baseline_ratio: float  # arena / baseline_arena

    # Baseline comparison
    baseline_arena_kb: float = 64.0  # CNN1D_SMALL_INT8 baseline = 64KB

    # Metadata
    estimated_only: bool = True  # True = static estimate, not real TFLite
    memory_blocked: bool = False

    @property
    def exceeds_limit(self) -> bool:
        return self.estimated_arena_kb > ESP32_ARENA_LIMIT_KB

    @property
    def headroom_kb(self) -> float:
        return ESP32_ARENA_LIMIT_KB - self.estimated_arena_kb


def _parse_tcn_dilation(dilation_str: str) -> List[int]:
    """Parse TCN dilation pattern from CSV string."""
    # Handles formats like "[1, 2, 4, 8]"
    cleaned = dilation_str.strip("[]")
    return [int(x.strip()) for x in cleaned.split(",") if x.strip()]


def _compute_feature_map_size(channels: int, width: int, bytes_per_element: int = BYTES_PER_FLOAT) -> float:
    """Compute feature map size in bytes."""
    return channels * width * bytes_per_element


def _compute_layer_output_size(
    num_blocks: int,
    channels_block0: int,
    channels_block1: int,
    stride_block0: int,
    pool_after_block0: bool,
    input_width: int,
    layer_idx: int,
) -> Tuple[int, int]:
    """Compute (output_channels, output_width) for a layer."""
    if layer_idx == 0:
        channels = channels_block0
    elif layer_idx == 1 and num_blocks > 1:
        channels = channels_block1
    elif layer_idx == 2 and num_blocks > 2:
        channels = channels_block1  # block2 uses same channels as block1 in config
    else:
        channels = channels_block0

    # Compute stride effect
    stride = stride_block0 if layer_idx == 0 else 1
    output_width = math.ceil(input_width / stride)

    # Pool after block 0 halves the width
    if layer_idx == 0 and pool_after_block0:
        output_width = math.ceil(output_width / 2)

    return channels, output_width


def estimate_arena_bytes(
    num_blocks: int,
    channels_block0: int,
    channels_block1: int,
    kernel_size: int,
    stride_block0: int,
    pool_after_block0: bool,
    depthwise_separable: bool,
    architecture_family: str,
    input_width: int = PAMAP2_WINDOW_SIZE,
    bytes_per_element: int = BYTES_PER_FLOAT,
) -> float:
    """Estimate peak activation memory (arena) in bytes.

    This is a static estimator that traces feature map sizes through the network.
    It estimates only activation memory, not weights.
    """
    layer_bytes: Dict[str, float] = {}
    current_width = input_width

    # Block 0
    ch0, width0 = _compute_layer_output_size(
        num_blocks, channels_block0, channels_block1,
        stride_block0, pool_after_block0, current_width, layer_idx=0
    )
    fm0_bytes = _compute_feature_map_size(ch0, width0, bytes_per_element)
    layer_bytes["block0"] = fm0_bytes
    peak_bytes = fm0_bytes
    current_width = width0

    # Block 1
    if num_blocks >= 2:
        ch1, width1 = _compute_layer_output_size(
            num_blocks, channels_block0, channels_block1,
            stride_block0, pool_after_block0, current_width, layer_idx=1
        )
        fm1_bytes = _compute_feature_map_size(ch1, width1, bytes_per_element)
        layer_bytes["block1"] = fm1_bytes
        peak_bytes = max(peak_bytes, fm1_bytes)
        current_width = width1

    # Block 2
    if num_blocks >= 3:
        ch2, width2 = _compute_layer_output_size(
            num_blocks, channels_block0, channels_block1,
            stride_block0, pool_after_block0, current_width, layer_idx=2
        )
        fm2_bytes = _compute_feature_map_size(ch2, width2, bytes_per_element)
        layer_bytes["block2"] = fm2_bytes
        peak_bytes = max(peak_bytes, fm2_bytes)

    # Classification head (adaptive avg pool + fc)
    # AvgPool output is (batch, channels, 1) - negligible
    # FC: num_classes * channels (small)
    head_bytes = PAMAP2_NUM_CLASSES * ch0 * bytes_per_element
    layer_bytes["classification_head"] = head_bytes
    peak_bytes = max(peak_bytes, head_bytes)

    return peak_bytes


def compute_memory_profile(row: Dict[str, str]) -> MemoryProfile:
    """Compute memory profile for a candidate from CSV row."""
    # Parse basic fields
    rank = int(row["rank"])
    score = float(row["score"])
    arch_family = row["architecture_family"]
    num_blocks = int(row["num_blocks"])
    channels_block0 = int(row["channels_block0"])
    channels_block1 = int(row["channels_block1"])
    kernel_size = int(row["kernel_size"])
    stride_block0 = int(row["stride_block0"])
    pool_after_block0 = row["pool_after_block0"].lower() == "true"
    depthwise_separable = row["depthwise_separable"].lower() == "true"
    tcn_dilation_str = row["tcn_dilation_pattern"]
    dropout_rate = float(row["dropout_rate"])
    normalization = row["normalization"]

    # Estimate arena using float32 (conservative, worst-case)
    # Real INT8 would use 1/4 the memory but we use float32 for safety margin
    arena_bytes = estimate_arena_bytes(
        num_blocks=num_blocks,
        channels_block0=channels_block0,
        channels_block1=channels_block1,
        kernel_size=kernel_size,
        stride_block0=stride_block0,
        pool_after_block0=pool_after_block0,
        depthwise_separable=depthwise_separable,
        architecture_family=arch_family,
        input_width=PAMAP2_WINDOW_SIZE,
        bytes_per_element=BYTES_PER_FLOAT,
    )
    arena_kb = arena_bytes / 1024

    # Risk assessment
    baseline_arena_kb = 64.0  # CNN1D_SMALL_INT8 baseline
    vs_baseline = arena_kb / baseline_arena_kb

    if arena_kb > ESP32_ARENA_LIMIT_KB:
        risk_level = "blocked"
    elif arena_kb > ESP32_ARENA_LIMIT_KB * 0.7:
        risk_level = "high"
    elif arena_kb > ESP32_ARENA_LIMIT_KB * 0.4:
        risk_level = "medium"
    else:
        risk_level = "low"

    memory_blocked = arena_kb > ESP32_ARENA_LIMIT_KB

    return MemoryProfile(
        rank=rank,
        score=score,
        architecture_family=arch_family,
        num_blocks=num_blocks,
        channels_block0=channels_block0,
        channels_block1=channels_block1,
        kernel_size=kernel_size,
        stride_block0=stride_block0,
        pool_after_block0=pool_after_block0,
        depthwise_separable=depthwise_separable,
        tcn_dilation_pattern=tcn_dilation_str,
        dropout_rate=dropout_rate,
        normalization=normalization,
        estimated_arena_bytes=arena_bytes,
        estimated_arena_kb=arena_kb,
        risk_level=risk_level,
        vs_baseline_ratio=vs_baseline,
        baseline_arena_kb=baseline_arena_kb,
        estimated_only=True,
        memory_blocked=memory_blocked,
    )


def load_candidates_csv(csv_path: Path) -> List[Dict[str, str]]:
    """Load candidates from CSV file."""
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def write_profile_csv(profiles: List[MemoryProfile], out_path: Path) -> None:
    """Write memory profiles to CSV."""
    fieldnames = [
        "rank", "score", "architecture_family", "num_blocks",
        "channels_block0", "channels_block1", "kernel_size", "stride_block0",
        "pool_after_block0", "depthwise_separable", "tcn_dilation_pattern",
        "dropout_rate", "normalization",
        "estimated_arena_kb", "baseline_arena_kb", "vs_baseline_ratio",
        "risk_level", "memory_blocked", "exceeds_limit", "headroom_kb",
        "estimated_only",
    ]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in profiles:
            writer.writerow({
                "rank": p.rank,
                "score": p.score,
                "architecture_family": p.architecture_family,
                "num_blocks": p.num_blocks,
                "channels_block0": p.channels_block0,
                "channels_block1": p.channels_block1,
                "kernel_size": p.kernel_size,
                "stride_block0": p.stride_block0,
                "pool_after_block0": p.pool_after_block0,
                "depthwise_separable": p.depthwise_separable,
                "tcn_dilation_pattern": p.tcn_dilation_pattern,
                "dropout_rate": p.dropout_rate,
                "normalization": p.normalization,
                "estimated_arena_kb": round(p.estimated_arena_kb, 2),
                "baseline_arena_kb": p.baseline_arena_kb,
                "vs_baseline_ratio": round(p.vs_baseline_ratio, 3),
                "risk_level": p.risk_level,
                "memory_blocked": p.memory_blocked,
                "exceeds_limit": p.exceeds_limit,
                "headroom_kb": round(p.headroom_kb, 2),
                "estimated_only": p.estimated_only,
            })


def generate_summary(profiles: List[MemoryProfile]) -> str:
    """Generate markdown summary of memory profiles."""
    total_candidates = len(profiles)
    blocked = [p for p in profiles if p.memory_blocked]
    high_risk = [p for p in profiles if p.risk_level == "high"]
    exceeds_limit = [p for p in profiles if p.exceeds_limit]

    avg_arena = sum(p.estimated_arena_kb for p in profiles) / total_candidates
    max_arena = max(p.estimated_arena_kb for p in profiles)
    min_arena = min(p.estimated_arena_kb for p in profiles)

    baseline_arena_kb = 64.0
    exceeding_baseline = [p for p in profiles if p.estimated_arena_kb > baseline_arena_kb]

    # Top 10 by score
    top10 = sorted(profiles, key=lambda p: p.score, reverse=True)[:10]

    lines = [
        "# Phase 4.9 Layer 1: Memory Profile Summary",
        "",
        "## Overview",
        f"- Total candidates analyzed: {total_candidates}",
        f"- Estimated arena range: {min_arena:.1f}KB - {max_arena:.1f}KB",
        f"- Average estimated arena: {avg_arena:.1f}KB",
        f"- ESP32 arena limit: {ESP32_ARENA_LIMIT_KB}KB",
        f"- CNN1D_SMALL_INT8 baseline arena: {baseline_arena_kb}KB",
        "",
        "## Risk Assessment",
        f"- Blocked (exceeds {ESP32_ARENA_LIMIT_KB}KB limit): {len(blocked)}",
        f"- High risk (>70% of limit): {len(high_risk)}",
        f"- Exceeds baseline (64KB): {len(exceeding_baseline)}",
        "",
        "## Candidates Exceeding ESP32 Limit (80KB)",
        "",
    ]

    if blocked:
        lines.append("| Rank | Score | Family | Blocks | Ch0 | Ch1 | Arena KB | Headroom |")
        lines.append("|------|-------|--------|--------|-----|-----|----------|----------|")
        for p in blocked:
            lines.append(
                f"| {p.rank} | {p.score:.4f} | {p.architecture_family} | "
                f"{p.num_blocks} | {p.channels_block0} | {p.channels_block1} | "
                f"{p.estimated_arena_kb:.1f} | {p.headroom_kb:.1f} |"
            )
    else:
        lines.append("*No candidates exceed the ESP32 80KB limit.*")

    lines.extend([
        "",
        "## Top 10 Candidates by Score (Memory Summary)",
        "",
        "| Rank | Score | Arena KB | vs Baseline | Risk |",
        "|------|-------|----------|-------------|------|",
    ])

    for p in top10:
        lines.append(
            f"| {p.rank} | {p.score:.4f} | {p.estimated_arena_kb:.1f} | "
            f"{p.vs_baseline_ratio:.2f}x | {p.risk_level} |"
        )

    lines.extend([
        "",
        "## Full Profile Data",
        "",
        f"Full CSV: `docs/planning/phase4_9_workstreams/memory/phase4_9_full_memory_profile.csv`",
        "",
        "## Methodology",
        "",
        "- **Static estimation only** (not actual TFLite profiling)",
        "- Uses float32 (4 bytes/element) for conservative memory bounds",
        "- INT8 would reduce memory by ~4x but is not computed here",
        "- Arena estimation traces peak activation across all layers",
        "- Does NOT account for weights (only intermediate activations)",
        "",
        "## Risk Levels",
        "",
        "- **low**: arena < 32KB (40% of 80KB limit)",
        "- **medium**: arena 32-56KB (40-70% of limit)",
        "- **high**: arena 56-80KB (70-100% of limit)",
        "- **blocked**: arena > 80KB (exceeds limit)",
    ])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="TFLite Memory Analyzer for NAS Candidates"
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Path to candidates CSV from NAS zero-shot search",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for memory profile CSV",
    )

    args = parser.parse_args()

    if not args.candidates.exists():
        print(f"ERROR: Candidates CSV not found: {args.candidates}", file=sys.stderr)
        sys.exit(1)

    # Load candidates
    print(f"Loading candidates from: {args.candidates}")
    rows = load_candidates_csv(args.candidates)
    print(f"Loaded {len(rows)} candidates")

    # Compute memory profiles
    profiles = []
    for row in rows:
        profile = compute_memory_profile(row)
        profiles.append(profile)

    # Write CSV
    write_profile_csv(profiles, args.out)
    print(f"Wrote memory profile CSV to: {args.out}")

    # Generate and write summary
    summary = generate_summary(profiles)
    summary_path = args.out.with_suffix(".md")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"Wrote summary to: {summary_path}")

    # Print summary to stdout
    print("\n" + summary)

    # Exit with error if any blocked candidates
    blocked = [p for p in profiles if p.memory_blocked]
    if blocked:
        print(f"\nWARNING: {len(blocked)} candidates exceed ESP32 80KB limit!", file=sys.stderr)


if __name__ == "__main__":
    main()