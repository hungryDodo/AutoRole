"""Validated, CLI-overridable replay PPO experiment defaults."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import yaml


EXPERIMENT_CONFIG_SCHEMA = "autorole.replay-ppo-experiment"
CONFIG_CONTROL_ARGUMENTS = frozenset(
    {"experiment_config", "dry_run", "out", "policy_dir"}
)


def load_replay_experiment_argv(
    path: str | Path, *, valid_arguments: Iterable[str]
) -> tuple[list[str], dict[str, object]]:
    """Translate validated YAML defaults into argparse input.

    The caller appends the real command line after this result, so explicit CLI
    values win. Mutation controls stay outside the config by design.
    """

    source = Path(path)
    source_bytes = source.read_bytes()
    payload = yaml.safe_load(source_bytes) or {}
    if (
        payload.get("schema") != EXPERIMENT_CONFIG_SCHEMA
        or payload.get("schema_version") != 1
    ):
        raise ValueError("unsupported replay PPO experiment config schema")
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        raise ValueError("experiment config arguments must be a mapping")
    valid = set(valid_arguments)
    invalid = (set(arguments) - valid) | (set(arguments) & CONFIG_CONTROL_ARGUMENTS)
    if invalid:
        raise ValueError(f"unsupported experiment config arguments: {sorted(invalid)}")

    argv: list[str] = []
    for name, value in arguments.items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        elif isinstance(value, list):
            if not value:
                raise ValueError(f"experiment argument {name} cannot be empty")
            argv.extend([flag, *(str(item) for item in value)])
        elif value is None or isinstance(value, dict):
            raise ValueError(f"experiment argument {name} must be a scalar or list")
        else:
            argv.extend([flag, str(value)])
    return argv, {
        "schema": EXPERIMENT_CONFIG_SCHEMA,
        "path": str(source),
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
        "argument_names": sorted(arguments),
    }


__all__ = ["EXPERIMENT_CONFIG_SCHEMA", "load_replay_experiment_argv"]
