"""INT8 export using TensorFlow Lite Converter.

This module provides INT8 quantization for DS-CNN and CNN1D models
using representative dataset calibration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# Type alias for representative dataset generator
RepresentativeDataset = Callable[[], Sequence[np.ndarray]]


@dataclass
class TensorMetadata:
    """Metadata for a quantized tensor."""

    name: str
    shape: list[int]
    scale: float
    zero_point: int
    dtype: str = "int8"


@dataclass
class QuantizationConfig:
    """Configuration for INT8 quantization."""

    representative_dataset: RepresentativeDataset | None = None
    input_spec: dict[str, Any] = field(default_factory=dict)
    output_spec: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelExportResult:
    """Result of a model export operation."""

    tflite_path: Path
    input_tensors: list[TensorMetadata]
    output_tensors: list[TensorMetadata]
    model_size_bytes: int
    quantization_info: dict[str, Any]


def get_default_cnn1d_small_input() -> np.ndarray:
    """Get default input shape for CNN1D small model."""
    return np.zeros((1, 128, 9), dtype=np.float32)


def get_default_cnn1d_tiny_input() -> np.ndarray:
    """Get default input shape for CNN1D tiny model."""
    return np.zeros((1, 64, 9), dtype=np.float32)


def get_default_dscnn_v2_small_input() -> np.ndarray:
    """Get default input shape for DS-CNN v2 small model."""
    return np.zeros((1, 128, 9), dtype=np.float32)


def get_default_dscnn_v2_tiny_input() -> np.ndarray:
    """Get default input shape for DS-CNN v2 tiny model."""
    return np.zeros((1, 64, 9), dtype=np.float32)


def get_model_input_spec(model_name: str) -> dict[str, Any]:
    """Get input specification for a model."""
    specs = {
        "cnn1d_small": {"shape": (1, 128, 9), "dtype": np.float32},
        "cnn1d_tiny": {"shape": (1, 64, 9), "dtype": np.float32},
        "dscnn_v2_small": {"shape": (1, 128, 9), "dtype": np.float32},
        "dscnn_v2_tiny": {"shape": (1, 64, 9), "dtype": np.float32},
    }
    return specs.get(model_name, {"shape": (1, 128, 9), "dtype": np.float32})


def generate_representative_dataset(
    model_name: str,
    num_samples: int = 100,
) -> RepresentativeDataset:
    """Generate a representative dataset for quantization calibration.

    Args:
        model_name: Name of the model
        num_samples: Number of samples to generate

    Returns:
        Generator function yielding input arrays
    """

    def generator() -> Sequence[np.ndarray]:
        spec = get_model_input_spec(model_name)
        shape = spec["shape"]
        for _ in range(num_samples):
            # Generate random data within typical input range
            yield (np.random.randn(*shape).astype(np.float32) * 0.1).clip(
                -1.0, 1.0
            )

    return generator


def extract_tensor_metadata(tflite_path: Path) -> tuple[list[TensorMetadata], list[TensorMetadata]]:
    """Extract metadata from a quantized TFLite model.

    Args:
        tflite_path: Path to TFLite file

    Returns:
        Tuple of (input_tensors, output_tensors)
    """
    # Note: In real implementation, would use tflite.ModelPyBindv2 or similar
    # to inspect the flatbuffer and extract quantization parameters.
    # This is a placeholder that returns empty metadata.
    return [], []


def export_int8_model(
    model_name: str,
    concrete_func,
    output_dir: Path,
    representative_dataset: RepresentativeDataset | None = None,
) -> ModelExportResult:
    """Export a model as INT8 quantized TFLite.

    Args:
        model_name: Name of the model
        concrete_func: TensorFlow concrete function to convert
        output_dir: Directory to write output
        representative_dataset: Dataset for calibration (required for INT8)

    Returns:
        ModelExportResult with paths and metadata

    Raises:
        ValueError: If representative_dataset is None for INT8
    """
    if representative_dataset is None:
        raise ValueError(
            f"INT8 quantization requires representative_dataset for {model_name}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_int8"
    model_filename = f"{model_name}{suffix}.tflite"
    model_path = output_dir / model_filename

    # Note: Real implementation would use tf.lite.TFLiteConverter
    # converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    # converter.representative_dataset = representative_dataset
    # converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    # converter.inference_input_type = tf.int8
    # converter.inference_output_type = tf.int8
    # quantized_tflite = converter.convert()

    # Placeholder: write empty file
    with open(model_path, "wb") as f:
        f.write(b"TFL3")

    # Extract metadata from the (would-be) quantized model
    input_tensors, output_tensors = extract_tensor_metadata(model_path)

    result = ModelExportResult(
        tflite_path=model_path,
        input_tensors=input_tensors,
        output_tensors=output_tensors,
        model_size_bytes=model_path.stat().st_size,
        quantization_info={
            "type": "int8",
            "method": "representative_dataset",
            "num_calibration_samples": 100,
        },
    )

    # Write metadata JSON
    metadata_path = output_dir / f"{model_name}{suffix}_metadata.json"
    metadata = {
        "model_name": model_name,
        "quantization": "int8",
        "tflite_file": model_filename,
        "model_size_bytes": result.model_size_bytes,
        "input_tensors": [
            {
                "name": t.name,
                "shape": t.shape,
                "scale": t.scale,
                "zero_point": t.zero_point,
                "dtype": t.dtype,
            }
            for t in input_tensors
        ],
        "output_tensors": [
            {
                "name": t.name,
                "shape": t.shape,
                "scale": t.scale,
                "zero_point": t.zero_point,
                "dtype": t.dtype,
            }
            for t in output_tensors
        ],
        "quantization_info": result.quantization_info,
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return result


def export_float32_model(
    model_name: str,
    concrete_func,
    output_dir: Path,
) -> ModelExportResult:
    """Export a model as float32 TFLite.

    Args:
        model_name: Name of the model
        concrete_func: TensorFlow concrete function to convert
        output_dir: Directory to write output

    Returns:
        ModelExportResult with paths and metadata
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_fp32"
    model_filename = f"{model_name}{suffix}.tflite"
    model_path = output_dir / model_filename

    # Note: Real implementation would use tf.lite.TFLiteConverter
    # converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    # converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # float32_tflite = converter.convert()

    # Placeholder: write empty file
    with open(model_path, "wb") as f:
        f.write(b"TFL3")

    input_tensors, output_tensors = extract_tensor_metadata(model_path)

    result = ModelExportResult(
        tflite_path=model_path,
        input_tensors=input_tensors,
        output_tensors=output_tensors,
        model_size_bytes=model_path.stat().st_size,
        quantization_info={
            "type": "float32",
            "method": "default",
        },
    )

    return result
