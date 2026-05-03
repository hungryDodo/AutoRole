#!/usr/bin/env python3
"""
Phase 4.14 Design Space Candidate Generator
Generates 500 raw candidates across CNN1D, DS-CNN, TCN-lite, Pooled-MLP, SHARED_BACKBONE families.
Filters by feasibility (arena <= 128KB preferred <= 80KB) and produces three output CSVs.
"""

import csv
import random
import math
from itertools import product

OUTPUT_DIR = "/home/appuser/projects/AutoRole/docs/planning/phase4_14_workstreams/design_space"

# Configuration
FAMILIES = ["CNN1D", "DSCNN", "TCN_LITE", "POOLED_MLP", "SHARED_BACKBONE"]
BLOCKS_OPTIONS = [1, 2, 3, 4]
CHANNELS_OPTIONS = [8, 16, 24, 32, 48, 64]
KERNEL_SIZES = [3, 5, 7, 9, 11]
STRIDES = [1, 2, 4]
POOL_SIZES = [1, 2, 4]
DEPTHWISE_OPTIONS = [True, False]
NORMALIZATION_OPTIONS = ["batch_norm", "layer_norm", "none"]
DROPOUT_OPTIONS = [0.0, 0.1, 0.2, 0.3]
HEAD_HIDDEN_OPTIONS = [0, 32, 64, 128]
ROLE_COUNT = 1

INPUT_SEQ_LEN = 100
INPUT_FEATURES = 27

# Known baselines to include explicitly
BASELINES = {
    "CNN1D_SMALL": {
        "family": "CNN1D", "blocks": 2, "channels": 16, "kernel_size": 5,
        "stride": 1, "pool_size": 2, "depthwise": False, "normalization": "batch_norm",
        "dropout": 0.1, "head_hidden": 0, "role_count": 1
    },
    "CNN1D_TINY": {
        "family": "CNN1D", "blocks": 1, "channels": 16, "kernel_size": 5,
        "stride": 1, "pool_size": 2, "depthwise": False, "normalization": "batch_norm",
        "dropout": 0.1, "head_hidden": 0, "role_count": 1
    },
    "dscnn_memsafe_tiny_stride4": {
        "family": "DSCNN", "blocks": 2, "channels": 8, "kernel_size": 3,
        "stride": 4, "pool_size": 1, "depthwise": True, "normalization": "layer_norm",
        "dropout": 0.0, "head_hidden": 0, "role_count": 1
    }
}

def estimate_params(family, blocks, channels, kernel_size, stride, pool_size,
                    depthwise, head_hidden, input_features=INPUT_FEATURES):
    """Estimate parameter count based on family and architecture."""
    if family == "POOLED_MLP":
        # Pooled MLP: embedding -> pool -> MLP head
        embed_params = input_features * channels * blocks
        head_params = channels * head_hidden + head_hidden
        return embed_params + head_params

    # CNN family calculations
    total_params = 0

    for b in range(blocks):
        # Conv layer params
        if depthwise:
            # Depthwise: channels * kernel_size (per channel)
            conv_params = channels * kernel_size
        else:
            # Standard: in_channels * out_channels * kernel_size
            conv_params = input_features * channels * kernel_size

        total_params += conv_params

        # Normalization params (per channel)
        if family == "DSCNN":
            total_params += channels * 2  # Layer norm: scale + bias
        elif family == "TCN_LITE":
            total_params += channels * 2  # Batch norm: scale + bias

        input_features = channels  # Update for next block

    # Head MLP params
    if head_hidden > 0:
        total_params += channels * head_hidden + head_hidden

    return total_params


def estimate_macs(family, blocks, channels, kernel_size, stride, pool_size,
                  depthwise, head_hidden, input_seq=INPUT_SEQ_LEN, input_features=INPUT_FEATURES):
    """Estimate MACs for [100, 27] input."""
    seq_len = input_seq

    if family == "POOLED_MLP":
        # Pooled MLP: mainly embedding MACs
        macs = input_features * channels * blocks * seq_len
        if head_hidden > 0:
            macs += channels * head_hidden
        return macs

    for b in range(blocks):
        if depthwise:
            macs = channels * kernel_size * seq_len
        else:
            macs = input_features * channels * kernel_size * seq_len

        # Pooling
        if pool_size > 1:
            seq_len = seq_len // pool_size

        # Stride
        if stride > 1:
            seq_len = seq_len // stride

    # Head MACs
    if head_hidden > 0:
        macs += channels * head_hidden

    return macs


def compute_latency_us(family, blocks, channels, kernel_size, stride, pool_size,
                       depthwise, head_hidden):
    """Compute estimated latency using family-specific heuristics."""
    if family == "CNN1D":
        base = 20000 + blocks * 5000 + channels * 100 + kernel_size * 500
    elif family == "DSCNN":
        base = 40000 + blocks * 8000 + channels * 150 + kernel_size * 800
    elif family == "TCN_LITE":
        base = 35000 + blocks * 6000 + channels * 120 + kernel_size * 600
    elif family == "POOLED_MLP":
        base = 15000 + blocks * 3000 + head_hidden * 50
    elif family == "SHARED_BACKBONE":
        base = 25000 + blocks * 4000 + channels * 80
    else:
        base = 30000

    # Add overhead for pooling and stride
    if pool_size > 1:
        base += pool_size * 1000
    if stride > 1:
        base += stride * 800

    return base


def compute_peak_bytes(params, bits=32):
    """Compute peak bytes for parameters (float32=4 bytes, int8=1 byte)."""
    bytes_per_param = bits // 8
    return params * bytes_per_param


def compute_arena_kb(peak_bytes):
    """Compute arena in KB."""
    return peak_bytes / 1024


def generate_random_candidate(exclude_baselines=True):
    """Generate a random candidate configuration."""
    family = random.choice(FAMILIES)

    # Pool size only matters for families that use pooling
    pool_size = random.choice(POOL_SIZES) if family in ["CNN1D", "DSCNN"] else 1

    return {
        "family": family,
        "blocks": random.choice(BLOCKS_OPTIONS),
        "channels": random.choice(CHANNELS_OPTIONS),
        "kernel_size": random.choice(KERNEL_SIZES),
        "stride": random.choice(STRIDES),
        "pool_size": pool_size,
        "depthwise": random.choice(DEPTHWISE_OPTIONS) if family in ["CNN1D", "DSCNN"] else False,
        "normalization": random.choice(NORMALIZATION_OPTIONS),
        "dropout": random.choice(DROPOUT_OPTIONS),
        "head_hidden": random.choice(HEAD_HIDDEN_OPTIONS),
        "role_count": ROLE_COUNT
    }


def candidate_to_row(candidate, candidate_id):
    """Convert candidate dict to CSV row with estimates."""
    est_params = {k: v for k, v in candidate.items() if k not in ["role_count", "normalization", "dropout"]}
    params_est = estimate_params(**est_params)
    macs_est = estimate_macs(**est_params)

    peak_bytes = compute_peak_bytes(params_est, bits=32)
    arena_kb = compute_arena_kb(peak_bytes)

    latency_us = compute_latency_us(**est_params)

    return {
        "candidate_id": candidate_id,
        "family": candidate["family"],
        "blocks": candidate["blocks"],
        "channels": candidate["channels"],
        "kernel_size": candidate["kernel_size"],
        "stride": candidate["stride"],
        "pool_size": candidate["pool_size"],
        "depthwise": candidate["depthwise"],
        "normalization": candidate["normalization"],
        "dropout": candidate["dropout"],
        "head_hidden": candidate["head_hidden"],
        "role_count": candidate["role_count"],
        "params_est": params_est,
        "macs_est": macs_est,
        "peak_bytes_est": peak_bytes,
        "arena_kb_est": arena_kb,
        "latency_us_est": latency_us
    }


def compute_proxy_score(arena_kb, latency_us, channels):
    """Compute proxy score for ranking candidates."""
    arena_score = 0.5 * (1 - arena_kb / 128)
    latency_score = 0.3 * (1 / (1 + latency_us / 100000))
    channel_score = 0.2 * (channels / 64)
    return arena_score + latency_score + channel_score


def write_csv(filepath, rows, fieldnames):
    """Write rows to CSV file."""
    with open(filepath, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    random.seed(42)

    candidates_raw = []
    candidate_id = 0

    # Add baselines first
    for name, config in BASELINES.items():
        row = candidate_to_row(config, candidate_id)
        row["candidate_id"] = f"{name}"
        candidates_raw.append(row)
        candidate_id += 1

    # Generate remaining random candidates
    while len(candidates_raw) < 500:
        candidate = generate_random_candidate()
        row = candidate_to_row(candidate, candidate_id)
        candidates_raw.append(row)
        candidate_id += 1

    # Write raw candidates
    fieldnames = ["candidate_id", "family", "blocks", "channels", "kernel_size",
                  "stride", "pool_size", "depthwise", "normalization", "dropout",
                  "head_hidden", "role_count", "params_est", "macs_est",
                  "peak_bytes_est", "arena_kb_est", "latency_us_est"]

    write_csv(f"{OUTPUT_DIR}/phase4_14_candidates_raw.csv", candidates_raw, fieldnames)
    print(f"Written {len(candidates_raw)} raw candidates")

    # Filter feasible (arena <= 128 KB)
    feasible = [c for c in candidates_raw if c["arena_kb_est"] <= 128]
    write_csv(f"{OUTPUT_DIR}/phase4_14_candidates_feasible.csv", feasible, fieldnames)
    print(f"Written {len(feasible)} feasible candidates")

    # Compute proxy scores and rank
    for c in candidates_raw:
        c["proxy_score"] = compute_proxy_score(c["arena_kb_est"], c["latency_us_est"], c["channels"])

    # Sort by proxy score (descending)
    ranked = sorted(candidates_raw, key=lambda x: x["proxy_score"], reverse=True)

    # Ensure baselines are always included
    baseline_ids = set(BASELINES.keys())

    # Get baselines from candidates_raw (they're already there with proper ids)
    proxy_train_baselines = [c for c in candidates_raw if c["candidate_id"] in baseline_ids]

    # Get non-baseline candidates sorted by proxy score
    non_baselines = [c for c in candidates_raw if c["candidate_id"] not in baseline_ids]
    non_baselines_sorted = sorted(non_baselines, key=lambda x: x["proxy_score"], reverse=True)

    # Take top (120 - num_baselines) non-baselines
    remaining_slots = 120 - len(BASELINES)
    proxy_train = proxy_train_baselines + non_baselines_sorted[:remaining_slots]

    # Re-sort the final set
    proxy_train = sorted(proxy_train, key=lambda x: x["proxy_score"], reverse=True)

    fieldnames_with_score = fieldnames + ["proxy_score"]
    write_csv(f"{OUTPUT_DIR}/phase4_14_proxy_train_candidates.csv", proxy_train, fieldnames_with_score)
    print(f"Written {len(proxy_train)} proxy-train candidates")

    print("\nDone!")


if __name__ == "__main__":
    main()