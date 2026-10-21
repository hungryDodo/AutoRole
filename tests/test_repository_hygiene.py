from __future__ import annotations

import ast
from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {
    ".git",
    ".agents",
    ".researchops",
    ".venv",
    "__pycache__",
    "build",
    "generated",
    "node_modules",
}
TEST_SUITE_VARIABLES = (
    "UNIT_TESTS",
    "INTEGRATION_TESTS",
    "HARDWARE_TESTS",
    "CONFIRMATORY_TESTS",
    "LONG_TESTS",
)


def test_integer_reconstruction_reuses_canonical_topology() -> None:
    path = ROOT / "src/autorole/train/integer_reconstruction.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_topology" for node in tree.body)
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "autorole.train.reconstruction_evaluation"
        and {alias.name for alias in node.names if alias.asname is None} >= {"_metrics", "_topology"}
        for node in tree.body
    )


def test_agent_startup_is_small_and_has_no_historical_read_chain() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 300
    state = (ROOT / "ACTIVE_RESEARCH_STATE.yaml").read_text(encoding="utf-8")
    assert len(text.splitlines()) + len(state.splitlines()) <= 500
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


def test_native_codex_overlay_is_bounded_and_project_orchestrated() -> None:
    with (ROOT / ".codex/config.toml").open("rb") as stream:
        config = tomllib.load(stream)

    # The project pins only the control model/effort. Provider, approval and
    # permission policy remain host-owned.
    assert set(config) == {"model", "model_reasoning_effort", "agents", "plugins"}
    assert config["model"] == "gpt-6-astra"
    assert config["model_reasoning_effort"] == "medium"
    assert config["plugins"] == {"researchops-toolkit@personal": {"enabled": False}}
    agents = config["agents"]
    assert agents["enabled"] is True
    assert isinstance(agents["max_concurrent_threads_per_session"], int)
    assert 1 <= agents["max_concurrent_threads_per_session"] <= 3
    assert agents["max_depth"] == 1
    assert isinstance(agents["default_subagent_model"], str)
    assert agents["default_subagent_model"].strip()
    # Routine defaults must not silently become expensive reasoning presets.
    # Difficult tasks can still request stronger per-task overrides.
    assert agents["default_subagent_reasoning_effort"] in {"low", "medium"}
    assert agents["default_subagent_model"] == "gpt-5.6-luna"
    for name in ("readonly_scout", "bounded_worker", "critical_reviewer"):
        role = agents[name]
        assert role["description"].strip()
        assert (ROOT / ".codex" / role["config_file"]).is_file()


def test_native_codex_roles_are_registered_with_bounded_permissions() -> None:
    role_paths = sorted((ROOT / ".codex/agents").glob("*.toml"))
    assert 1 <= len(role_paths) <= 3
    with (ROOT / ".codex/config.toml").open("rb") as stream:
        agents = tomllib.load(stream)["agents"]
    registered = {name: value for name, value in agents.items() if isinstance(value, dict)}
    assert {Path(role["config_file"]).name for role in registered.values()} == {
        path.name for path in role_paths
    }
    required = {
        "name",
        "description",
        "model",
        "model_reasoning_effort",
        "developer_instructions",
    }
    expected = {
        "readonly_scout": ("gpt-5.6-luna", "low", "read-only"),
        "bounded_worker": ("gpt-5.6-terra", "medium", None),
        "critical_reviewer": ("gpt-6-astra", "high", "read-only"),
    }

    for path in role_paths:
        with path.open("rb") as stream:
            role = tomllib.load(stream)
        assert role["name"] in registered
        assert (ROOT / ".codex" / registered[role["name"]]["config_file"]).resolve() == path.resolve()
        assert frozenset(role) in {
            frozenset(required),
            frozenset(required | {"sandbox_mode"}),
        }, path
        for key in ("name", "description", "model", "developer_instructions"):
            assert isinstance(role[key], str) and role[key].strip(), f"{path}: {key}"
        assert role["model_reasoning_effort"] in {"low", "medium", "high", "xhigh"}
        assert (
            role["model"],
            role["model_reasoning_effort"],
            role.get("sandbox_mode"),
        ) == expected[role["name"]]
        if role.get("sandbox_mode") == "read-only":
            assert "do not edit" in role["developer_instructions"].lower()


def test_native_codex_skill_discovery_preserves_researchops_links() -> None:
    skills = ROOT / ".agents/skills"
    dispatch = skills / "astra-orchestrator/SKILL.md"
    text = dispatch.read_text(encoding="utf-8")
    frontmatter = text.split("---", 2)[1]
    assert "name: astra-orchestrator" in frontmatter
    assert "description:" in frontmatter
    # Dispatch is on demand, not a copy of the model catalog or research workflow.
    assert len(text.splitlines()) <= 60
    assert not re.search(r"gpt-\d", text)
    assert "explicit failure" in text
    assert "final diff" in text
    assert "astra-orchestrator" in (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for name in ("experimental-research", "research-engineering", "software-development"):
        link = skills / name
        assert link.is_symlink(), name
        assert (link / "SKILL.md").is_file(), name
