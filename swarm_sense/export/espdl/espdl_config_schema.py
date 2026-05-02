"""ESP-DL export config schema.

YAML configuration for ESP-DL model conversion via ESP-PPQ.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class InputSpec:
    """Input tensor specification."""
    shape: list[int]  # e.g. [1, 128, 9]
    dtype: str = "float32"
    name: str = "input"


@dataclass
class QuantizationSpec:
    """Quantization configuration for ESP-PPQ."""
    format: str = "QDQ"  # Quantize-Dequantize format
    scheme: str = "WSym"  # Weighted symmetric
    input_dtype: str = "float32"
    output_dtype: str = "int8"
    calibration_samples: int = 100


@dataclass
class ESPDLConfig:
    """ESP-DL export configuration."""
    model_name: str
    architecture: str  # ds_cnn_v2, cnn1d, etc.
    input_spec: InputSpec = field(default_factory=InputSpec)
    quantization: QuantizationSpec = field(default_factory=QuantizationSpec)
    batch_norm_folding: bool = True  # Required for DS-CNN (BatchNorm not supported by ESP-DL)
    export_test_values: bool = True
    output_dir: str = "artifacts/espdl"

    def to_yaml(self) -> dict:
        """Convert to YAML-serializable dict."""
        return {
            "model_name": self.model_name,
            "architecture": self.architecture,
            "input_shape": self.input_spec.shape,
            "input_dtype": self.input_spec.dtype,
            "input_name": self.input_spec.name,
            "quantization": {
                "format": self.quantization.format,
                "scheme": self.quantization.scheme,
                "input_dtype": self.quantization.input_dtype,
                "output_dtype": self.quantization.output_dtype,
                "calibration_samples": self.quantization.calibration_samples,
            },
            "batch_norm_folding": self.batch_norm_folding,
            "export_test_values": self.export_test_values,
            "output_dir": self.output_dir,
        }

    @classmethod
    def from_yaml(cls, d: dict) -> "ESPDLConfig":
        """Load from YAML dict."""
        input_spec = InputSpec(
            shape=d.get("input_shape", [1, 128, 9]),
            dtype=d.get("input_dtype", "float32"),
            name=d.get("input_name", "input"),
        )
        quant_dict = d.get("quantization", {})
        quantization = QuantizationSpec(
            format=quant_dict.get("format", "QDQ"),
            scheme=quant_dict.get("scheme", "WSym"),
            input_dtype=quant_dict.get("input_dtype", "float32"),
            output_dtype=quant_dict.get("output_dtype", "int8"),
            calibration_samples=quant_dict.get("calibration_samples", 100),
        )
        return cls(
            model_name=d["model_name"],
            architecture=d["architecture"],
            input_spec=input_spec,
            quantization=quantization,
            batch_norm_folding=d.get("batch_norm_folding", True),
            export_test_values=d.get("export_test_values", True),
            output_dir=d.get("output_dir", "artifacts/espdl"),
        )


# Predefined configs for Phase 4.4-v3d memory-safe candidates
DSCNN_MEMSAFE_STRIDE2_CONFIG = ESPDLConfig(
    model_name="dscnn_memsafe_stride2_int8",
    architecture="ds_cnn_v2",
    input_spec=InputSpec(shape=[1, 128, 9], dtype="float32", name="input"),
    quantization=QuantizationSpec(format="QDQ", scheme="WSym", input_dtype="float32", output_dtype="int8"),
    batch_norm_folding=True,
)

DSCNN_MEMSAFE_MICRO_CONFIG = ESPDLConfig(
    model_name="dscnn_memsafe_micro_int8",
    architecture="ds_cnn_v2",
    input_spec=InputSpec(shape=[1, 128, 9], dtype="float32", name="input"),
    quantization=QuantizationSpec(format="QDQ", scheme="WSym", input_dtype="float32", output_dtype="int8"),
    batch_norm_folding=True,
)

CNN1D_SMALL_INT8_CONFIG = ESPDLConfig(
    model_name="cnn1d_small_int8",
    architecture="cnn1d",
    input_spec=InputSpec(shape=[1, 128, 9], dtype="float32", name="input"),
    quantization=QuantizationSpec(format="QDQ", scheme="WSym", input_dtype="float32", output_dtype="int8"),
    batch_norm_folding=False,  # CNN1D doesn't use BatchNorm
)


def validate_config(config: ESPDLConfig) -> list[str]:
    """Validate ESPDLConfig, return list of errors."""
    errors = []
    if config.architecture not in ("ds_cnn_v2", "cnn1d", "ds_cnn", "mlp"):
        errors.append(f"Unknown architecture: {config.architecture}")
    if len(config.input_spec.shape) != 3:
        errors.append(f"Input shape must be 3D, got {config.input_spec.shape}")
    if config.quantization.output_dtype not in ("int8", "int16", "float32"):
        errors.append(f"Unsupported output dtype: {config.quantization.output_dtype}")
    return errors