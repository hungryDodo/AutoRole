"""Phase 4.10 Python environment tests."""
import os, sys

def test_conda_python_exists():
    """Verify /opt/conda/bin/python exists."""
    assert os.path.exists("/opt/conda/bin/python"), "conda python not found"

def test_conda_can_import_torch():
    """Verify conda python has torch."""
    import subprocess
    r = subprocess.run(["/opt/conda/bin/python", "-c", "import torch"],
                       capture_output=True)
    assert r.returncode == 0, "torch not importable in conda python"

def test_autorole_data_root_set():
    """Verify AUTOROLE_DATA_ROOT is set."""
    assert os.environ.get("AUTOROLE_DATA_ROOT"), "AUTOROLE_DATA_ROOT not set"

if __name__ == "__main__":
    # Run with pytest or direct
    try:
        import pytest
        pytest.main([__file__, "-q"])
    except ImportError:
        # Run manually
        test_conda_python_exists()
        test_conda_can_import_torch()
        test_autorole_data_root_set()
        print("All tests passed")
