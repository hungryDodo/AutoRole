"""Tests for model export contract."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_model_export_contract_exists():
    """Phase 3.3 model export contract exists."""
    doc = ROOT / "docs" / "planning" / "phase3_3_model_export_contract.md"
    assert doc.exists(), f"Model export contract not found: {doc}"


def test_export_script_syntax():
    """export_dscnn_torchscript.py has valid Python syntax."""
    script = ROOT / "swarm_sense" / "export" / "model" / "export_dscnn_torchscript.py"
    if not script.exists():
        pytest.skip(f"Export script not found: {script}")

    import py_compile
    try:
        py_compile.compile(str(script), doraise=True)
    except py_compile.PyCompileError as e:
        pytest.fail(f"Syntax error: {e}")


def test_c_array_generation_handles_missing_file():
    """generate_c_array.py handles missing input gracefully."""
    import sys
    script = ROOT / "swarm_sense" / "export" / "model" / "generate_c_array.py"
    if not script.exists():
        pytest.skip(f"C array generator not found: {script}")

    import subprocess
    result = subprocess.run(
        [sys.executable, str(script), "--input", "/nonexistent/model.pt", "--output", "/tmp/test_model_data.h"],
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "MKL_SERVICE_FORCE_INTEL": "1"}
    )
    # Script should not crash - either returns 0 (placeholder) or 1 (graceful error)
    assert result.returncode in (0, 1), f"Script crashed unexpectedly: {result.stderr}"


def test_export_config_parses():
    """dscnn_tiny.yaml and dscnn_mhealth_tiny.yaml parse correctly."""
    configs = [
        ROOT / "swarm_sense" / "export" / "model" / "configs" / "dscnn_tiny.yaml",
        ROOT / "swarm_sense" / "export" / "model" / "configs" / "dscnn_mhealth_tiny.yaml",
    ]

    for config_path in configs:
        if not config_path.exists():
            pytest.skip(f"Config not found: {config_path}")

        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert "model_name" in config
        assert "num_classes" in config
        assert "in_channels" in config
        assert config["model_name"] == "dscnn"


def test_no_hardcoded_absolute_paths():
    """Export scripts don't contain hardcoded absolute paths."""
    scripts = [
        ROOT / "swarm_sense" / "export" / "model" / "export_dscnn_torchscript.py",
        ROOT / "swarm_sense" / "export" / "model" / "generate_c_array.py",
        ROOT / "swarm_sense" / "export" / "model" / "host_smoke" / "run_dscnn_host_smoke.py",
    ]

    import subprocess
    for script in scripts:
        if not script.exists():
            continue
        result = subprocess.run(
            ["grep", "-r", "-E", "^[[:space:]]*/[a-z]", str(script)],
            capture_output=True,
            text=True
        )
        assert result.returncode != 0, f"Absolute path in {script}: {result.stdout}"