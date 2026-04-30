"""Tests for config resolution (env var substitution + fallback candidates)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from swarm_sense.config import (
    ConfigError,
    _deep_merge,
    _resolve_dict,
    _resolve_env_var,
    get_artifacts_dir,
    get_dataset_path,
    load_config,
)


class TestResolveEnvVar:
    """Unit tests for _resolve_env_var."""

    def test_non_string_passthrough(self):
        assert _resolve_env_var(42) == 42
        assert _resolve_env_var(None) is None
        assert _resolve_env_var(["a", "b"]) == ["a", "b"]

    def test_no_env_var_passthrough(self):
        result = _resolve_env_var("plain_string")
        assert result == "plain_string"

    def test_unset_env_var_returns_original(self, monkeypatch):
        monkeypatch.delenv("SWARM_TEST_VAR", raising=False)
        result = _resolve_env_var("${SWARM_TEST_VAR}")
        assert result == "${SWARM_TEST_VAR}"

    def test_set_env_var_resolved(self, monkeypatch):
        monkeypatch.setenv("SWARM_TEST_VAR", "/test/path")
        result = _resolve_env_var("${SWARM_TEST_VAR}")
        assert result == "/test/path"

    def test_fallback_used_when_env_unset(self, monkeypatch, tmp_path):
        monkeypatch.delenv("SWARM_TEST_VAR", raising=False)
        # Use an actual existing path as fallback (tmp_path is guaranteed to exist)
        result = _resolve_env_var(
            "${SWARM_TEST_VAR}",
            fallback_candidates=[str(tmp_path)]
        )
        assert result == str(tmp_path)

    def test_fallback_skips_none_values(self, monkeypatch, tmp_path):
        monkeypatch.delenv("SWARM_TEST_VAR", raising=False)
        # Use tmp_path which exists as fallback
        result = _resolve_env_var(
            "${SWARM_TEST_VAR}",
            fallback_candidates=[None, "", str(tmp_path)]
        )
        assert result == str(tmp_path)

    def test_env_var_takes_precedence_over_fallback(self, monkeypatch):
        monkeypatch.setenv("SWARM_TEST_VAR", "/env/path")
        result = _resolve_env_var(
            "${SWARM_TEST_VAR}",
            fallback_candidates=["/fallback/path"]
        )
        assert result == "/env/path"

    def test_fallback_skips_nonexistent_paths(self, monkeypatch):
        monkeypatch.delenv("SWARM_TEST_VAR", raising=False)
        result = _resolve_env_var(
            "${SWARM_TEST_VAR}",
            fallback_candidates=["/nonexistent/path", "/tmp"]
        )
        assert result == "/tmp"


class TestResolveDict:
    """Unit tests for _resolve_dict."""

    def test_nested_env_var_resolution(self, monkeypatch):
        monkeypatch.setenv("SWARM_NESTED_VAR", "/resolved/value")
        data = {
            "top": {
                "value": "${SWARM_NESTED_VAR}"
            }
        }
        result = _resolve_dict(data)
        assert result["top"]["value"] == "/resolved/value"

    def test_list_values_resolved(self, monkeypatch):
        monkeypatch.setenv("SWARM_LIST_VAR", "/list/path")
        data = {
            "items": [
                "${SWARM_LIST_VAR}",
                "static",
                42
            ]
        }
        result = _resolve_dict(data)
        assert result["items"] == ["/list/path", "static", 42]


class TestDeepMerge:
    """Unit tests for _deep_merge."""

    def test_simple_override(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3}

    def test_nested_merge(self):
        base = {"top": {"a": 1, "b": 2}}
        override = {"top": {"b": 3, "c": 4}}
        result = _deep_merge(base, override)
        assert result == {"top": {"a": 1, "b": 3, "c": 4}}


class TestLoadConfig:
    """Integration tests for load_config."""

    def test_load_config_resolves_env_vars(self, monkeypatch, tmp_path):
        # Create minimal config files
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        project_file = config_dir / "project.example.yaml"
        project_file.write_text("""
datasets:
  test_ds:
    path: "${SWARM_TEST_DS_PATH}"
artifacts:
  base_dir: "${SWARM_TEST_ARTIFACTS}"
""")
        monkeypatch.setenv("SWARM_TEST_DS_PATH", "/resolved/ds")
        monkeypatch.setenv("SWARM_TEST_ARTIFACTS", "/resolved/artifacts")

        result = load_config(
            config_path=project_file,
            local_path=None
        )
        assert result["datasets"]["test_ds"]["path"] == "/resolved/ds"
        assert result["artifacts"]["base_dir"] == "/resolved/artifacts"

    def test_config_file_not_found(self):
        with pytest.raises(ConfigError, match="Config file not found"):
            load_config(config_path=Path("/nonexistent/config.yaml"))


class TestGetDatasetPath:
    """Unit tests for get_dataset_path."""

    def test_missing_dataset_raises(self, monkeypatch):
        monkeypatch.setenv("SWARM_SENSE_UCI_HAR_PATH", "/uci/path")
        monkeypatch.setenv("SWARM_SENSE_WISDM_PATH", "/wisdm/path")
        # Create a minimal project config
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text("""
datasets:
  uci_har:
    path: "${SWARM_SENSE_UCI_HAR_PATH}"
""")
            monkeypatch.chdir(tmpdir)
            cfg = load_config(config_path=config_path)
            with pytest.raises(ConfigError, match="not found in config"):
                get_dataset_path("nonexistent", cfg)


class TestConfigWithEnvVar:
    """Tests using the actual project config."""

    def test_uci_har_path_resolved_from_env_or_fallback(self, monkeypatch, tmp_path):
        """UCI_HAR path resolves from env var or fallback candidates."""
        # Create a clean config that bypasses local.yaml override
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        project_file = config_dir / "project.example.yaml"
        project_file.write_text("""
datasets:
  uci_har:
    path: "${SWARM_SENSE_UCI_HAR_PATH}"
    fallback_candidates:
      - "/nonexistent/fallback"
    layout: "uci_har_nested"
artifacts:
  base_dir: "${SWARM_SENSE_ARTIFACTS_DIR}"
""")
        monkeypatch.setenv("SWARM_SENSE_UCI_HAR_PATH", "/custom/uci/path")
        cfg = load_config(config_path=project_file, local_path=None)
        assert cfg["datasets"]["uci_har"]["path"] == "/custom/uci/path"

    def test_artifacts_dir_unresolved_without_env_var(self, monkeypatch):
        """Artifacts base_dir is unresolved placeholder when env var not set."""
        monkeypatch.delenv("SWARM_SENSE_ARTIFACTS_DIR", raising=False)
        cfg = load_config()
        # Without env var, should return the placeholder
        assert "${SWARM_SENSE_ARTIFACTS_DIR}" in cfg["artifacts"]["base_dir"]
