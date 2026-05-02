"""
TFLite Memory Analyzer — Server-Side Pre-Filter Tool
====================================================
Estimates peak memory usage of TFLite models without running TensorFlow.
Used to pre-filter models before shipping to Windows/ESP32 board tests.

Uses TensorFlow Lite Python Interpreter (from .venv-tflite) to parse models.
For flatbuffer-only parsing (no TensorFlow dep), see manual_parse variant.

ESP32-S3 Internal DRAM: ~284 KB
"""

from __future__ import annotations

import csv
import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# TensorFlow dtype to byte size
DTYPE_TO_BYTES = {
    np.float32: 4,
    np.float16: 2,
    np.int8: 1,
    np.uint8: 1,
    np.int16: 2,
    np.uint16: 2,
    np.int32: 4,
    np.int64: 8,
    np.bool_: 1,
}


@dataclass
class TensorInfo:
    """Single tensor summary."""
    name: str
    index: int
    shape: tuple[int, ...]
    dtype: type
    bytes: int
    classification: str  # 'input', 'output', 'intermediate', 'constant'


@dataclass
class TFLiteModelInfo:
    """
    Parses a .tflite file and extracts memory-relevant information.

    Usage:
        model = TFLiteModelInfo.from_file("model.tflite")
        print(model.get_largest_tensor())
        print(model.get_estimated_peak_activation())
        model.to_json()
    """
    path: str
    tensors: list[TensorInfo] = field(default_factory=list)
    input_indices: list[int] = field(default_factory=list)
    output_indices: list[int] = field(default_factory=list)
    op_types: list[str] = field(default_factory=list)
    file_size_bytes: int = 0

    @classmethod
    def from_file(cls, path: str) -> "TFLiteModelInfo":
        """Parse a .tflite file using TensorFlow Lite Interpreter."""
        import tensorflow as tf

        path = str(Path(path).resolve())

        # Suppress TF warnings during parsing
        import os
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

        interpreter = tf.lite.Interpreter(model_path=path)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        all_tensors = interpreter.get_tensor_details()

        # Determine input/output indices
        input_indices = [inp["index"] for inp in input_details]
        output_indices = [out["index"] for out in output_details]

        # Build tensor list
        tensors = []
        for t in all_tensors:
            dtype = np.dtype(t["dtype"])
            shape = tuple(t["shape"])
            n_bytes = int(np.prod(shape)) * DTYPE_TO_BYTES.get(dtype, 4)

            if t["index"] in input_indices:
                classification = "input"
            elif t["index"] in output_indices:
                classification = "output"
            elif "constant" in t["name"].lower() or "arith" in t["name"].lower():
                classification = "constant"
            else:
                classification = "intermediate"

            tensors.append(TensorInfo(
                name=t["name"],
                index=t["index"],
                shape=shape,
                dtype=dtype,
                bytes=n_bytes,
                classification=classification,
            ))

        # Get op types from interpreter
        op_types = []
        for op in interpreter._get_ops_details():  # pylint: disable=protected-access
            if hasattr(op, "op_details") and hasattr(op.op_details, "opcode_index"):
                # opcode index lookup
                try:
                    op_types.append(interpreter._interpreter.OpCodeToName(op.op_details.opcode_index))  # pylint: disable=protected-access
                except Exception:
                    op_types.append(f"op_{op.op_details.opcode_index}")
            elif hasattr(op, "opcode_index"):
                try:
                    op_types.append(interpreter._interpreter.OpCodeToName(op.opcode_index))  # pylint: disable=protected-access
                except Exception:
                    op_types.append(f"op_{op.opcode_index}")

        file_size_bytes = Path(path).stat().st_size

        return cls(
            path=path,
            tensors=tensors,
            input_indices=input_indices,
            output_indices=output_indices,
            op_types=op_types,
            file_size_bytes=file_size_bytes,
        )

    def get_tensors(self) -> list[TensorInfo]:
        """List all tensors."""
        return self.tensors

    def get_largest_tensor(self) -> TensorInfo | None:
        """Return the single largest tensor by byte size."""
        if not self.tensors:
            return None
        return max(self.tensors, key=lambda t: t.bytes)

    def get_total_tensor_bytes(self) -> int:
        """Sum of all tensor byte sizes."""
        return sum(t.bytes for t in self.tensors)

    def get_total_intermediate_bytes(self) -> int:
        """Sum of intermediate (non-constant, non-input/output) tensor bytes."""
        return sum(t.bytes for t in self.tensors if t.classification == "intermediate")

    def get_estimated_peak_activation(self) -> TensorInfo | None:
        """Largest intermediate tensor — proxy for peak activation memory."""
        intermediates = [t for t in self.tensors if t.classification == "intermediate"]
        if not intermediates:
            return None
        return max(intermediates, key=lambda t: t.bytes)

    def get_peak_activation_bytes(self) -> int:
        """Estimated peak activation bytes (largest intermediate)."""
        peak = self.get_estimated_peak_activation()
        return peak.bytes if peak else 0

    def get_input_bytes(self) -> int:
        """Total input tensor bytes."""
        return sum(t.bytes for t in self.tensors if t.classification == "input")

    def get_output_bytes(self) -> int:
        """Total output tensor bytes."""
        return sum(t.bytes for t in self.tensors if t.classification == "output")

    def get_op_list(self) -> list[str]:
        """List of operator types used in the model."""
        return self.op_types

    def estimate_tflm_arena_requirements(self, extra_buffer_bytes: int = 4096) -> dict:
        """
        Estimate minimum TFLM arena size needed.
        This is a rough estimate — actual TFLM needs more for op working buffers.
        """
        peak_activation = self.get_peak_activation_bytes()
        input_bytes = self.get_input_bytes()
        output_bytes = self.get_output_bytes()

        # TFLM arena must hold: inputs + outputs + peak activation + some overhead
        min_arena = peak_activation + input_bytes + output_bytes + extra_buffer_bytes

        return {
            "peak_activation_bytes": peak_activation,
            "input_bytes": input_bytes,
            "output_bytes": output_bytes,
            "estimated_min_arena_bytes": min_arena,
            "estimated_min_arena_kb": min_arena / 1024,
        }

    def would_fit_in_esp32s3_dram(self, dram_kb: float = 284.0) -> tuple[bool, str]:
        """
        Check if model would fit in ESP32-S3 internal DRAM (~284 KB).
        Returns (fits, reason).
        """
        peak = self.get_peak_activation_bytes()
        dram_bytes = dram_kb * 1024

        if peak <= dram_bytes:
            return True, f"Peak tensor {peak:,} B <= DRAM {dram_bytes:,.0f} B"
        else:
            excess = peak - dram_bytes
            return False, f"Peak tensor {peak:,} B exceeds DRAM by {excess:,} B ({excess/1024:.1f} KB)"

    def to_dict(self) -> dict:
        """Return analysis results as a dict."""
        largest = self.get_largest_tensor()
        peak_act = self.get_estimated_peak_activation()
        arena_est = self.estimate_tflm_arena_requirements()
        fits_esp32s3, fit_reason = self.would_fit_in_esp32s3_dram()

        return {
            "path": self.path,
            "file_size_bytes": self.file_size_bytes,
            "num_tensors": len(self.tensors),
            "num_inputs": len(self.input_indices),
            "num_outputs": len(self.output_indices),
            "total_tensor_bytes": self.get_total_tensor_bytes(),
            "total_intermediate_bytes": self.get_total_intermediate_bytes(),
            "largest_tensor": {
                "name": largest.name,
                "shape": [int(dim) for dim in largest.shape],
                "bytes": int(largest.bytes),
                "classification": largest.classification,
            } if largest else None,
            "peak_activation": {
                "name": peak_act.name,
                "shape": [int(dim) for dim in peak_act.shape],
                "bytes": int(peak_act.bytes),
            } if peak_act else None,
            "input_bytes": arena_est["input_bytes"],
            "output_bytes": arena_est["output_bytes"],
            "estimated_min_arena_bytes": arena_est["estimated_min_arena_bytes"],
            "estimated_min_arena_kb": arena_est["estimated_min_arena_kb"],
            "would_fit_esp32s3": fits_esp32s3,
            "esp32s3_fit_reason": fit_reason,
            "op_types": self.op_types,
            "tensors": [
                {
                    "name": t.name,
                    "index": t.index,
                    "shape": [int(dim) for dim in t.shape],
                    "dtype": str(t.dtype),
                    "bytes": int(t.bytes),
                    "classification": t.classification,
                }
                for t in self.tensors
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        """JSON output of analysis."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_csv(self) -> str:
        """CSV output of tensor analysis (most important columns)."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["name", "index", "shape", "dtype", "bytes", "classification"])
        for t in self.tensors:
            writer.writerow([t.name, t.index, list(t.shape), str(t.dtype), t.bytes, t.classification])
        return output.getvalue()

    def print_summary(self) -> None:
        """Print human-readable summary to stdout."""
        largest = self.get_largest_tensor()
        peak_act = self.get_estimated_peak_activation()
        arena_est = self.estimate_tflm_arena_requirements()
        fits_esp32s3, fit_reason = self.would_fit_in_esp32s3_dram()

        print(f"\n{'='*60}")
        print(f"TFLite Memory Analyzer: {Path(self.path).name}")
        print(f"{'='*60}")
        print(f"File size:      {self.file_size_bytes:,} B ({self.file_size_bytes/1024:.1f} KB)")
        print(f"Total tensors:  {len(self.tensors)}")
        print(f"Inputs:        {len(self.input_indices)}")
        print(f"Outputs:       {len(self.output_indices)}")
        print(f"Op types:      {', '.join(self.op_types) if self.op_types else 'N/A'}")
        print()
        print(f"Largest tensor:    {largest.name}")
        print(f"  Shape: {largest.shape}, Dtype: {largest.dtype}, Size: {largest.bytes:,} B ({largest.bytes/1024:.1f} KB)")
        print(f"  Class: {largest.classification}")
        print()
        if peak_act:
            print(f"Peak activation:   {peak_act.name}")
            print(f"  Shape: {peak_act.shape}, Size: {peak_act.bytes:,} B ({peak_act.bytes/1024:.1f} KB)")
        print()
        print(f"Memory Estimates:")
        print(f"  Input bytes:           {arena_est['input_bytes']:,}")
        print(f"  Output bytes:          {arena_est['output_bytes']:,}")
        print(f"  Peak activation:      {arena_est['peak_activation_bytes']:,}")
        print(f"  Est. min arena:       {arena_est['estimated_min_arena_bytes']:,} ({arena_est['estimated_min_arena_kb']:.1f} KB)")
        print()
        print(f"ESP32-S3 DRAM check (~284 KB):")
        print(f"  {'PASS' if fits_esp32s3 else 'BLOCK'} — {fit_reason}")
        print(f"{'='*60}\n")


def analyze_model(path: str) -> TFLiteModelInfo:
    """Convenience function to parse and analyze a TFLite model."""
    model = TFLiteModelInfo.from_file(path)
    return model


def analyze_batch(model_paths: list[str]) -> list[TFLiteModelInfo]:
    """
    Analyze multiple models in batch.

    Args:
        model_paths: List of paths to .tflite model files.

    Returns:
        List of TFLiteModelInfo objects.
    """
    return [TFLiteModelInfo.from_file(path) for path in model_paths]


def generate_batch_report(
    models: list[TFLiteModelInfo],
    output_path: str | Path,
    format: str = "json",
) -> None:
    """
    Generate a batch report for multiple analyzed models.

    Args:
        models: List of TFLiteModelInfo objects.
        output_path: Output file path.
        format: Report format ('json' or 'csv').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        report = {
            "total_models": len(models),
            "models": [m.to_dict() for m in models],
        }
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
    elif format == "csv":
        import csv

        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "model_name", "file_size_bytes", "num_tensors",
                "peak_activation_bytes", "estimated_min_arena_bytes",
                "would_fit_esp32s3",
            ])
            for m in models:
                fits, _ = m.would_fit_in_esp32s3_dram()
                writer.writerow([
                    Path(m.path).stem,
                    m.file_size_bytes,
                    len(m.tensors),
                    m.get_peak_activation_bytes(),
                    m.estimate_tflm_arena_requirements()["estimated_min_arena_bytes"],
                    fits,
                ])


def main() -> None:
    """CLI entry point."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="TFLite Memory Analyzer")
    parser.add_argument("model", help="Path to .tflite file")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument("--csv", action="store_true", help="Output CSV tensor table")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary print")
    args = parser.parse_args()

    model = TFLiteModelInfo.from_file(args.model)

    if args.json:
        print(model.to_json())
    elif args.csv:
        print(model.to_csv())
    else:
        model.print_summary()
        if not model.would_fit_in_esp32s3_dram()[0]:
            sys.exit(1)  # Exit 1 if model won't fit — useful for CI pre-filtering


if __name__ == "__main__":
    main()
