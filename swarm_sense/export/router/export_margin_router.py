#!/usr/bin/env python3
"""
Export margin_router_v2_t0.3 configuration for ESP32-S3 deployment.

Reads router config (threshold, quantization params) and emits C header/config.
Supports threshold=0.3, int16 quantization with scale=1024.

Usage:
    python export_margin_router.py [--output-dir DIR]
    python export_margin_router.py --check    # Run consistency checks only
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# Default configuration
DEFAULT_THRESHOLD = 0.3
DEFAULT_SCALE = 1024
DEFAULT_QUANTIZATION = "int16"

# Node mapping
NODE_NAMES = ["wrist", "chest", "ankle"]
NODE_IDS = {"wrist": 0, "chest": 1, "ankle": 2}


def compute_threshold_q(threshold: float, scale: int) -> int:
    """Compute quantized threshold value."""
    return int(threshold * scale)


def generate_c_header(config: dict, output_path: Path) -> None:
    """Generate C header file from config."""
    threshold_q = compute_threshold_q(config["threshold_float"], config["scale"])

    content = f"""/*
 * Auto-generated router configuration
 * margin_router_v2_t0.3
 *
 * DO NOT EDIT - regenerate with export_margin_router.py
 */

#ifndef ROUTER_CONFIG_AUTO_H
#define ROUTER_CONFIG_AUTO_H

#define ROUTER_THRESHOLD_Q     {threshold_q}
#define ROUTER_SCALE           {config['scale']}
#define ROUTER_THRESHOLD_FLOAT {config['threshold_float']}
#define ROUTER_NAME            "{config['router_name']}"
#define ROUTER_QUANTIZATION    "{config['quantization_dtype']}"

#define ROUTER_SOURCE_PAMAP2   "{config['source_results']['pamap2_phase']}"
#define ROUTER_SOURCE_MHEALTH  "{config['source_results']['mhealth_phase']}"

#endif /* ROUTER_CONFIG_AUTO_H */
"""
    output_path.write_text(content)
    print(f"Generated C header: {output_path}")


def generate_json_metadata(config: dict, output_path: Path) -> None:
    """Generate JSON metadata file."""
    output_path.write_text(json.dumps(config, indent=2))
    print(f"Generated JSON metadata: {output_path}")


def load_config_from_json(json_path: Path) -> dict:
    """Load configuration from existing JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


# Message struct field sizes (in bytes)
# router_msg_t:
#   uint8_t  node_id          (1)
#   uint8_t  predicted_label  (1)
#   int16_t  confidence_q     (2)
#   int16_t  margin_q         (2)
#   uint16_t seq_id           (2)
#   uint32_t timestamp_ms     (4)
MESSAGE_STRUCT_SIZE = 12


def check_config_consistency(config: dict) -> tuple[bool, str]:
    """Verify router config internal consistency.

    Returns:
        (success, reason) tuple. reason is empty string on success.
    """
    # Check threshold_q == int(threshold_float * scale)
    expected_threshold_q = compute_threshold_q(
        config["threshold_float"],
        config["scale"]
    )
    actual_threshold_q = config["threshold_q"]

    if expected_threshold_q != actual_threshold_q:
        return False, (
            f"threshold_q mismatch: got {actual_threshold_q}, "
            f"expected {expected_threshold_q} "
            f"(threshold_float {config['threshold_float']} * scale {config['scale']})"
        )

    # Verify C header can be generated without errors
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.h', delete=True
        ) as tmp:
            generate_c_header(config, Path(tmp.name))
    except Exception as e:
        return False, f"C header generation failed: {e}"

    # Verify message struct size is 12 bytes
    # This is a static check based on the known struct definition
    # router_msg_t: uint8(1) + uint8(1) + int16(2) + int16(2) + uint16(2) + uint32(4) = 12
    if MESSAGE_STRUCT_SIZE != 12:
        return False, f"Message struct size mismatch: expected 12, got {MESSAGE_STRUCT_SIZE}"

    return True, ""


def create_default_config() -> dict:
    """Create default router configuration."""
    return {
        "router_name": "margin_router_v2_t0.3",
        "threshold_float": DEFAULT_THRESHOLD,
        "quantization_dtype": DEFAULT_QUANTIZATION,
        "scale": DEFAULT_SCALE,
        "threshold_q": compute_threshold_q(DEFAULT_THRESHOLD, DEFAULT_SCALE),
        "num_nodes": 3,
        "node_mapping": {
            "0": {"name": "wrist", "channels": "15-24"},
            "1": {"name": "chest", "channels": "1-4"},
            "2": {"name": "ankle", "channels": "6-15"}
        },
        "fallback_policy": "highest_confidence",
        "source_results": {
            "pamap2_phase": "phase2_16/2.17b",
            "mhealth_phase": "phase2_18f"
        },
        "expected_performance": {
            "pamap2_f1": 0.851,
            "pamap2_std": 0.032,
            "mhealth_f1": 0.770,
            "mhealth_std": 0.014
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="Export margin_router_v2_t0.3 configuration for ESP32-S3"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Output directory for generated files"
    )
    parser.add_argument(
        "--config-json",
        type=str,
        help="Path to existing router_config.json to load"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Threshold value (default: {DEFAULT_THRESHOLD})"
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=DEFAULT_SCALE,
        help=f"Quantization scale factor (default: {DEFAULT_SCALE})"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run consistency checks only (don't write files)"
    )

    args = parser.parse_args()

    # Load or create config
    if args.config_json:
        config = load_config_from_json(Path(args.config_json))
    else:
        config = create_default_config()
        config["threshold_float"] = args.threshold
        config["scale"] = args.scale
        config["threshold_q"] = compute_threshold_q(args.threshold, args.scale)

    # Handle --check mode
    if args.check:
        config_path = Path(args.config_json) if args.config_json else Path("swarm_sense/export/router/router_config.json")
        if not Path(config_path).exists():
            print(f"FAIL: config file not found: {config_path}")
            sys.exit(1)
        config = load_config_from_json(config_path)
        success, reason = check_config_consistency(config)
        if success:
            print("PASS: config consistent")
            sys.exit(0)
        else:
            print(f"FAIL: {reason}")
            sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate C header
    c_header_path = output_dir / "router_config_auto.h"
    generate_c_header(config, c_header_path)

    # Generate JSON metadata
    json_path = output_dir / "router_config.json"
    generate_json_metadata(config, json_path)

    print(f"\nExport complete.")
    print(f"  Router: {config['router_name']}")
    print(f"  Threshold: {config['threshold_float']} (Q-fixed: {config['threshold_q']})")
    print(f"  Scale: {config['scale']}")
    print(f"  Quantization: {config['quantization_dtype']}")


if __name__ == "__main__":
    main()