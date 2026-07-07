"""NAS search runner with CLI interface.

This module provides the command-line interface for running NAS search
experiments with zero-shot proxy evaluation.

Usage:
    python -m swarm_sense.search.search_runner \
        --dataset pamap2 \
        --sample-candidates 1000 \
        --select-top 50 \
        --out docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv \
        --json-out docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

from swarm_sense.search.search_space import (
    ArchitectureConfig,
    count_possible_candidates,
)
from swarm_sense.search.candidate_generator import (
    generate_search_results,
    score_and_rank_candidates,
    sample_candidates,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="NAS search runner with zero-shot proxy evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="pamap2",
        help="Dataset name (default: pamap2)",
    )

    parser.add_argument(
        "--sample-candidates",
        type=int,
        default=1000,
        help="Number of candidates to sample (default: 1000)",
    )

    parser.add_argument(
        "--select-top",
        type=int,
        default=50,
        help="Number of top candidates to output (default: 50)",
    )

    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output CSV path for top candidates",
    )

    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Output JSON path for top candidates",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    return parser.parse_args()


def write_top_candidates_csv(
    candidates: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Write top candidates to CSV file."""
    if not candidates:
        return

    # Flatten the nested structure for CSV
    rows = []
    for item in candidates:
        config = item["config"]
        details = item["details"]
        row = {
            "rank": item["rank"],
            "score": item["score"],
            "architecture_family": config.get("architecture_family"),
            "num_blocks": config.get("num_blocks"),
            "channels_block0": config.get("channels_block0"),
            "channels_block1": config.get("channels_block1"),
            "kernel_size": config.get("kernel_size"),
            "stride_block0": config.get("stride_block0"),
            "pool_after_block0": config.get("pool_after_block0"),
            "depthwise_separable": config.get("depthwise_separable"),
            "tcn_dilation_pattern": str(config.get("tcn_dilation_pattern")),
            "dropout_rate": config.get("dropout_rate"),
            "normalization": config.get("normalization"),
            "peak_kb": details.get("peak_kb"),
            "expressiveness": details.get("expressiveness"),
            "latency_surrogate": details.get("latency_surrogate"),
            "risk_level": details.get("risk_level"),
            "memory_blocked": details.get("memory_blocked"),
        }
        rows.append(row)

    fieldnames = list(rows[0].keys())

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV output written to: {output_path}")


def write_top_candidates_json(
    candidates: List[Dict[str, Any]],
    output_path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Write top candidates to JSON file."""
    output = {
        "metadata": {
            "dataset": "pamap2",
            "total_sampled": len(candidates) * 10 if metadata is None else metadata.get("sampled_count", "N/A"),
            "top_n": len(candidates),
            "seed": 42,
        },
        "candidates": candidates,
    }

    if metadata:
        output["metadata"].update(metadata)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"JSON output written to: {output_path}")


def print_summary(results: Dict[str, Any], verbose: bool = False) -> None:
    """Print search results summary."""
    print("\n" + "=" * 60)
    print("NAS SEARCH SUMMARY")
    print("=" * 60)

    print(f"\nSampled Candidates: {results['sampled_count']}")
    print(f"Memory-Filtered (blocked): {results['memory_blocked_count']}")
    print(f"Feasible Candidates: {results['feasible_count']}")

    print(f"\nFamily Distribution (all sampled):")
    for fam, count in sorted(results["family_distribution"].items()):
        print(f"  {fam}: {count}")

    print(f"\nFamily Distribution (top {len(results['top_50_candidates'])}):")
    for fam, count in sorted(results["top_family_distribution"].items()):
        print(f"  {fam}: {count}")

    if results["any_beats_baseline"]:
        print("\n[OK] Some candidates theoretically beat CNN1D_SMALL_INT8 baseline")
    else:
        print("\n[!!] No candidates beat CNN1D_SMALL_INT8 baseline")

    print("\nTop-10 Candidates:")
    print("-" * 60)
    for item in results["top_10_candidates"]:
        config = item["config"]
        blocked = "[BLOCKED]" if item["details"].get("memory_blocked") else ""
        print(
            f"  #{item['rank']:2d} | {config['architecture_family']:5s} "
            f"| blocks={config['num_blocks']} "
            f"| ch0={config['channels_block0']:2d} ch1={config['channels_block1']:2d} "
            f"| k={config['kernel_size']} "
            f"| score={item['score']:.4f} "
            f"| peak={item['details'].get('peak_kb', 0):.1f}KB "
            f"{blocked}"
        )

    if verbose:
        print("\nTop-50 candidates (condensed):")
        for item in results["top_50_candidates"][:20]:
            config = item["config"]
            print(
                f"  #{item['rank']:2d} {config['architecture_family']:5s} "
                f"B={config['num_blocks']} "
                f"C0={config['channels_block0']:2d} C1={config['channels_block1']:2d} "
                f"K={config['kernel_size']} S={config['stride_block0']} "
                f"P={int(config['pool_after_block0'])} D={int(config['depthwise_separable'])} "
                f"score={item['score']:.4f}"
            )


def main() -> int:
    """Main entry point for the search runner."""
    args = parse_args()

    print(f"NAS Search Runner")
    print(f"================")
    print(f"Dataset: {args.dataset}")
    print(f"Sample candidates: {args.sample_candidates}")
    print(f"Select top: {args.select_top}")
    print(f"Random seed: {args.seed}")
    print()

    # Total possible candidates in search space
    total_possible = count_possible_candidates()
    print(f"Total search space size: {total_possible:,} configurations")

    # Generate and score candidates
    print("\nSampling candidates...")
    results = generate_search_results(
        num_samples=args.sample_candidates,
        seed=args.seed,
    )

    # Print summary
    print_summary(results, verbose=args.verbose)

    # Get top N candidates
    top_n = args.select_top
    top_candidates = results["top_50_candidates"][:top_n]

    # Write outputs
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_top_candidates_csv(top_candidates, out_path)

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        write_top_candidates_json(top_candidates, json_path, metadata=results)

    # Return 0 for success
    return 0


if __name__ == "__main__":
    sys.exit(main())
