from __future__ import annotations

import os
from pathlib import Path
import re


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
TEST_SUITE_VARIABLES = (
    "UNIT_TESTS",
    "INTEGRATION_TESTS",
    "HARDWARE_TESTS",
    "CONFIRMATORY_TESTS",
    "LONG_TESTS",
)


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


def test_agent_startup_is_small_and_has_no_historical_read_chain() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 300
    for retired in ("SPEC.md", "PLAN.md", "docs/planning", "terminal namespace"):
        assert retired not in text


def test_retired_parallel_governance_and_report_trees_are_absent() -> None:
    retired = (
        "PLAN.md",
        "SPEC.md",
        "CLEANUP_REPORT.md",
        "WEEKLY_PROGRESS_20260716_20260819.md",
        "configs/experiments",
        "configs/evidence",
        "docs/planning",
        "evidence",
        "experiments",
        "paper",
    )
    assert not [path for relative in retired if (path := ROOT / relative).exists()]


def test_only_one_experiment_index_exists_in_active_tree() -> None:
    indexes = [
        path
        for path in ROOT.rglob("*EXPERIMENT_INDEX*.jsonl")
        if not any(part in EXCLUDED_PARTS for part in path.parts)
    ]
    assert indexes == [ROOT / "EXPERIMENT_INDEX.jsonl"]


def test_every_retained_test_has_exactly_one_suite() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assignments: dict[str, list[str]] = {}
    for variable in TEST_SUITE_VARIABLES:
        match = re.search(
            rf"^{variable}\s*:=\s*\\\n(?P<body>(?:\t.*(?:\\\n|\n))+)",
            makefile,
            flags=re.MULTILINE,
        )
        assert match is not None, f"missing explicit {variable} assignment"
        assignments[variable] = re.findall(r"tests/test_[A-Za-z0-9_]+\.py", match.group("body"))

    owners: dict[str, list[str]] = {}
    for variable, paths in assignments.items():
        for path in paths:
            owners.setdefault(path, []).append(variable)

    retained = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").glob("test_*.py")
    }
    assert set(owners) == retained, (
        f"unclassified={sorted(retained - set(owners))}; "
        f"missing_files={sorted(set(owners) - retained)}"
    )
    duplicate = {path: suites for path, suites in owners.items() if len(suites) != 1}
    assert not duplicate, f"tests assigned to multiple suites: {duplicate}"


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
