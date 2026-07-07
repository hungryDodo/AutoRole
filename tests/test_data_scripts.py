import subprocess
import sys


def _run_script(args):
    return subprocess.run(args, text=True, capture_output=True, check=False)


def test_prepare_intel_lab_missing_data_is_clean(tmp_path):
    result = _run_script([
        sys.executable,
        "scripts/prepare_intel_lab.py",
        "--raw-dir",
        str(tmp_path / "missing_intel"),
    ])

    assert result.returncode == 2
    assert "No Intel Lab data file found" in result.stderr
    assert "Traceback" not in result.stderr


def test_prepare_lwsndr_missing_data_is_clean():
    result = _run_script([sys.executable, "scripts/prepare_lwsndr.py"])

    assert result.returncode == 2
    assert "No converted LWSNDR CSV found" in result.stderr
    assert "Traceback" not in result.stderr
