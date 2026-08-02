from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hardware/profile_firmware.py"


def _command(build_dir: Path, artifact_dir: Path, out: Path) -> list[str]:
    return [
        sys.executable,
        str(SCRIPT),
        "--build-dir",
        str(build_dir),
        "--artifact-dir",
        str(artifact_dir),
        "--out",
        str(out),
        "--label",
        "fixture",
        "--kernel",
        "scalar_q7",
    ]


def _dummy_build(
    path: Path,
    *,
    cmsis: bool = False,
    trained_checkpoint_sha256: str | None = None,
) -> None:
    (path / "zephyr").mkdir(parents=True)
    generated_dir = path / "generated"
    generated_dir.mkdir()
    trained = trained_checkpoint_sha256 is not None
    checkpoint_sha256 = trained_checkpoint_sha256 or "untrained"
    (generated_dir / "weights_autorole.h").write_text(
        "\n".join(
            (
                f"#define AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT {int(trained)}",
                f'#define AUTOROLE_EXPORT_CHECKPOINT_SHA256 "{checkpoint_sha256}"',
                '#define AUTOROLE_EXPORT_DATA_FINGERPRINT "fixture-data"',
                '#define AUTOROLE_EXPORT_CHECKPOINT_STAGE "fixture-stage"',
                "",
            )
        ),
        encoding="utf-8",
    )
    (path / "zephyr/zephyr.elf").write_bytes(b"not-an-elf")
    (path / "zephyr/zephyr.hex").write_text(":00000001FF\n", encoding="ascii")
    (path / "zephyr/.config").write_text("CONFIG_CPP=y\n", encoding="utf-8")
    (path / "zephyr/zephyr.dts").write_text("/dts-v1/;\n", encoding="utf-8")
    (path / "CMakeCache.txt").write_text(
        "\n".join(
            (
                f"ZEPHYR_BASE:PATH={ROOT}",
                "BOARD:STRING=fixture",
                f"AUTOROLE_GENERATED_DIR:PATH={generated_dir}",
                f"AUTOROLE_USE_CMSIS_NN:STRING={int(cmsis)}",
                "AUTOROLE_USE_DIRECT_DSP:STRING=0",
                "AUTOROLE_CMSIS_OUTPUT_TILE:STRING=16",
                "AUTOROLE_CMSIS_MESSAGE_BATCH:STRING=2",
                "",
            )
        ),
        encoding="utf-8",
    )


def test_profile_firmware_dry_run_is_non_mutating(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifacts"
    out = tmp_path / "report.json"

    result = subprocess.run(
        [*_command(tmp_path / "missing-build", artifact_dir, out), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["dry_run"] is True
    assert payload["replace"] is False
    assert not artifact_dir.exists()
    assert not out.exists()


def test_profile_firmware_rejects_report_inside_artifact_dir(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    artifact_dir = tmp_path / "artifacts"
    _dummy_build(build_dir)

    result = subprocess.run(
        _command(build_dir, artifact_dir, artifact_dir / "zephyr.hex"),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "outside --artifact-dir" in result.stderr
    assert not artifact_dir.exists()


def test_profile_firmware_requires_explicit_replacement(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    artifact_dir = tmp_path / "artifacts"
    out = tmp_path / "report.json"
    _dummy_build(build_dir)
    artifact_dir.mkdir()
    (artifact_dir / "zephyr.elf").write_bytes(b"existing")

    result = subprocess.run(
        _command(build_dir, artifact_dir, out),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "without --replace" in result.stderr
    assert (artifact_dir / "zephyr.elf").read_bytes() == b"existing"
    assert not out.exists()


def test_profile_firmware_rejects_mislabeled_kernel(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    artifact_dir = tmp_path / "artifacts"
    out = tmp_path / "report.json"
    _dummy_build(build_dir, cmsis=True)

    result = subprocess.run(
        _command(build_dir, artifact_dir, out),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "disagrees with CMake build cmsis_s8_s32_tile" in result.stderr
    assert not artifact_dir.exists()
    assert not out.exists()


def test_profile_firmware_rejects_header_outside_actual_generated_dir(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    artifact_dir = tmp_path / "artifacts"
    out = tmp_path / "report.json"
    _dummy_build(build_dir)
    other_header = tmp_path / "weights_autorole.h"
    other_header.write_text("// wrong header\n", encoding="utf-8")

    result = subprocess.run(
        [*_command(build_dir, artifact_dir, out), "--weights-header", str(other_header)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "disagrees with AUTOROLE_GENERATED_DIR" in result.stderr
    assert not artifact_dir.exists()


def test_profile_firmware_requires_checkpoint_matching_trained_header(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    artifact_dir = tmp_path / "artifacts"
    out = tmp_path / "report.json"
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"different")
    _dummy_build(build_dir, trained_checkpoint_sha256="a" * 64)

    missing = subprocess.run(
        _command(build_dir, artifact_dir, out),
        check=False,
        capture_output=True,
        text=True,
    )
    mismatched = subprocess.run(
        [*_command(build_dir, artifact_dir, out), "--checkpoint", str(checkpoint)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert missing.returncode == 2
    assert "requires --checkpoint evidence" in missing.stderr
    assert mismatched.returncode == 2
    assert "SHA-256 disagrees" in mismatched.stderr
    assert not artifact_dir.exists()
