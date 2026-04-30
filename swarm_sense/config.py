"""SwarmSense config loading with env var resolution and fallback candidates."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class ConfigError(Exception):
    """Config resolution error."""
    pass


def _resolve_env_var(value: Any, fallback_candidates: Optional[List[str]] = None) -> Any:
    """Resolve ${ENV_VAR} patterns in a string value."""
    if not isinstance(value, str):
        return value

    pattern = re.compile(r'\$\{([^}]+)\}')

    def replace_env_var(m):
        env_var = m.group(1)
        env_val = os.environ.get(env_var)
        if env_val is not None:
            return env_val
        if fallback_candidates:
            for candidate in fallback_candidates:
                if candidate and Path(candidate).exists():
                    return candidate
        return m.group(0)  # Return original if no resolution

    resolved = pattern.sub(replace_env_var, value)
    return resolved


def _resolve_dict(data: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Recursively resolve all ${ENV_VAR} in a dict."""
    context = context or {}
    resolved = {}

    for key, value in data.items():
        if isinstance(value, dict):
            # Check for fallback_candidates at this level
            fallback = value.get('fallback_candidates')
            resolved[key] = _resolve_dict(value, {**context, 'fallback_candidates': fallback})
        elif isinstance(value, list):
            resolved[key] = [
                _resolve_env_var(item, context.get('fallback_candidates'))
                if isinstance(item, str) else item
                for item in value
            ]
        elif isinstance(value, str):
            resolved[key] = _resolve_env_var(value, context.get('fallback_candidates'))
        else:
            resolved[key] = value

    return resolved


_DEFAULT_LOCAL_PATH = object()


def load_config(config_path: Optional[Path] = None, local_path=_DEFAULT_LOCAL_PATH) -> Dict[str, Any]:
    """Load and resolve config from YAML files.

    Resolution order (later overrides earlier):
    1. config/project.example.yaml (template with ${ENV_VAR} placeholders)
    2. config/local.yaml (local overrides, gitignored)
    3. environment variables

    Args:
        config_path: Path to project config. Defaults to config/project.example.yaml
        local_path: Path to local overrides. Defaults to config/local.yaml

    Returns:
        Resolved config dict with all ${ENV_VAR} replaced

    Raises:
        ConfigError: If required config key is missing and cannot be resolved
    """
    project_root = Path(__file__).parent
    config_path = config_path if config_path is not None else (project_root / "config" / "project.example.yaml")
    if local_path is _DEFAULT_LOCAL_PATH:
        local_path = project_root / "config" / "local.yaml"

    # Load project config
    if not Path(config_path).exists():
        raise ConfigError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Merge local overrides
    if local_path is not None and Path(local_path).exists():
        with open(local_path) as f:
            local_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, local_config)

    # Resolve env vars
    resolved = _resolve_dict(config)

    return resolved


def _deep_merge(base: Dict, overrides: Dict) -> Dict:
    """Deep merge overrides into base."""
    result = base.copy()
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def get_dataset_path(name: str, config: Optional[Dict[str, Any]] = None) -> Path:
    """Get resolved dataset path from config."""
    if config is None:
        config = load_config()

    datasets = config.get('datasets', {})
    if name not in datasets:
        raise ConfigError(f"Dataset '{name}' not found in config. Available: {list(datasets.keys())}")

    path = datasets[name].get('path')
    if not path:
        raise ConfigError(f"Dataset '{name}' has no path configured")

    return Path(path)


def get_artifacts_dir(config: Optional[Dict[str, Any]] = None) -> Path:
    """Get resolved artifacts directory from config."""
    if config is None:
        config = load_config()

    artifacts = config.get('artifacts', {})
    base_dir = artifacts.get('base_dir', '/tmp/swarm_sense_artifacts')
    return Path(base_dir)