"""Tests that ESP-IDF build artifacts are properly gitignored."""
from __future__ import annotations

import subprocess
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

def test_build_directory_ignored():
    """firmware/**/build/ should be gitignored."""
    gitignore = ROOT / ".gitignore"
    content = gitignore.read_text() if gitignore.exists() else ""
    patterns = content.split("\n")
    build_ignored = any("build" in p and "firmware" in p for p in patterns if p and not p.startswith("#"))
    assert build_ignored, "firmware/**/build/ pattern not found in .gitignore"

def test_managed_components_ignored():
    """firmware/**/managed_components/ should be gitignored."""
    gitignore = ROOT / ".gitignore"
    content = gitignore.read_text() if gitignore.exists() else ""
    patterns = content.split("\n")
    mc_ignored = any("managed_components" in p for p in patterns if p and not p.startswith("#"))
    assert mc_ignored, "firmware/**/managed_components/ not found in .gitignore"

def test_sdkconfig_ignored():
    """sdkconfig should be gitignored for firmware builds."""
    gitignore = ROOT / ".gitignore"
    content = gitignore.read_text() if gitignore.exists() else ""
    patterns = content.split("\n")
    sdk_ignored = any("sdkconfig" in p for p in patterns if p and not p.startswith("#"))
    assert sdk_ignored, "sdkconfig pattern not found in .gitignore"