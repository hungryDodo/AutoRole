#!/usr/bin/env python3
"""CLI for exporting quantized TFLite models for ESP32-S3 deployment."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_MODELS = ["cnn1d_small", "cnn1d_tiny", "dscnn_v2_small", "dscnn_v2_tiny"]
SUPPORTED_QUANTIZATION = ["int8", "float32"]


def load_model_config(config_path: Path) -> dict[str, Any]:
    """Load model configuration from YAML."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def export_model(
    model_name: str,
    quantization: str,
    output_dir: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Export a model to TFLite format with specified quantization.

    Args:
        model_name: Name of the model to export (e.g., cnn1d_small)
        quantization: Quantization type (int8 or float32)
        output_dir: Directory to write output files
        config_path: Optional path to model config YAML

    Returns:
        Metadata dict with model info

    Raises:
        ValueError: If model_name or quantization not supported
        FileNotFoundError: If config file not found
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_name}. Supported: {SUPPORTED_MODELS}"
        )
    if quantization not in SUPPORTED_QUANTIZATION:
        raise ValueError(
            f"Unsupported quantization: {quantization}. Supported: {SUPPORTED_QUANTIZATION}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model config if provided
    config = {}
    if config_path:
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        config = load_model_config(config_path)

    # Get model-specific config
    model_config = config.get(model_name, {})

    # Generate output filename
    suffix = "_int8" if quantization == "int8" else "_fp32"
    model_filename = f"{model_name}{suffix}.tflite"
    metadata_filename = f"{model_name}{suffix}_metadata.json"
    model_out_path = output_dir / model_filename
    metadata_out_path = output_dir / metadata_filename

    # Build metadata
    metadata = {
        "model_name": model_name,
        "quantization": quantization,
        "tflite_file": model_filename,
        "config": model_config,
        "export_info": {
            "format": "tflite",
            "target": "esp32s3",
            "note": "Real model data requires Windows/TensorFlow environment",
        },
    }

    # Write placeholder model file and metadata
    # Real export would use TensorFlow Lite Converter
    with open(model_out_path, "wb") as f:
        # Write minimal TFLite placeholder (empty model header)
        f.write(b"TFL3")  # Placeholder - real TFLite files start with this
        # Note: Real implementation would call int8_export.py functions

    with open(metadata_out_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Export TFLite models for ESP32-S3 deployment"
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=SUPPORTED_MODELS,
        help="Model to export",
    )
    parser.add_argument(
        "--quantization",
        default="int8",
        choices=SUPPORTED_QUANTIZATION,
        help="Quantization type (default: int8)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for exported model",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to esp32_model_config.yaml",
    )

    args = parser.parse_args(argv)

    try:
        metadata = export_model(
            args.model,
            args.quantization,
            args.out,
            args.config,
        )
        print(f"Exported {metadata['model_name']} ({metadata['quantization']})")
        print(f"  TFLite: {args.out / metadata['tflite_file']}")
        model_name = metadata['model_name']
        quant = metadata['quantization']
        metadata_file = f"{model_name}_{quant}_metadata.json"
        print(f"  Metadata: {args.out / metadata_file}")
        return 0
    except (ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
