from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".py", ".sh", ".ps1", ".cmake"}
CODE_NAMES = {"CMakeLists.txt", "Dockerfile", "Makefile"}
EXCLUDED_PARTS = {
    ".git",
    ".researchops",
    ".venv",
    "__pycache__",
    "build",
    "generated",
    "node_modules",
}
MAX_HANDWRITTEN_LINES = 600


def _is_handwritten_code(path: Path) -> bool:
    return path.name in CODE_NAMES or path.suffix in CODE_SUFFIXES


def _handwritten_code_files() -> list[Path]:
    paths = []
    for directory, dir_names, file_names in os.walk(ROOT):
        dir_names[:] = [
            name
            for name in dir_names
            if name not in EXCLUDED_PARTS and not name.startswith("build_")
        ]
        parent = Path(directory)
        paths.extend(
            path
            for name in file_names
            if _is_handwritten_code(path := parent / name)
        )
    return paths


def test_handwritten_code_files_stay_within_review_limit() -> None:
    oversized = []
    for path in _handwritten_code_files():
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > MAX_HANDWRITTEN_LINES:
            oversized.append(f"{path.relative_to(ROOT)}: {line_count}")

    assert not oversized, (
        "hand-written code files above 600 lines must be split by responsibility:\n"
        + "\n".join(sorted(oversized))
    )


def test_privileged_hardware_runner_uses_numeric_device_group_ids() -> None:
    text = (ROOT / "scripts/hardware/run_privileged.sh").read_text(encoding="utf-8")
    assert "-printf '%G\\n'" in text
    assert "-printf '%g\\n'" not in text
    assert 'OPENOCD_ROOT="${HOME}/.cache/autorole/openocd"' in text
    assert '"${OPENOCD_ROOT}:${OPENOCD_ROOT}:ro"' in text
    assert '-e "HOME=${HOME}"' in text
    assert 'AUTOROLE_HARDWARE_TMP_ROOT:-/tmp/autorole_board_farm' in text
    assert '/tmp/autorole_*' in text
    assert '"${HARDWARE_TMP_ROOT}:${HARDWARE_TMP_ROOT}"' in text
