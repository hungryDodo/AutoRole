"""Tests for Phase 4.0 model config YAML parsing."""
import os
import yaml
import pytest

def test_dscnn_config_parse():
    with open('swarm_sense/export/model/configs/dscnn_random.yaml') as f:
        cfg = yaml.safe_load(f)
    assert cfg['model_name'] == 'dscnn_random'
    assert cfg['architecture'] == 'ds_cnn'
    assert cfg['input_shape'] == [128, 9]
    assert cfg['num_classes'] == 8

def test_mlp_config_parse():
    with open('swarm_sense/export/model/configs/mlp_random.yaml') as f:
        cfg = yaml.safe_load(f)
    assert cfg['model_name'] == 'mlp_random'
    assert cfg['architecture'] == 'mlp'
    assert cfg['input_shape'] == [128, 9]
    assert cfg['num_classes'] == 8

def test_cnn1d_config_parse():
    with open('swarm_sense/export/model/configs/cnn1d_random.yaml') as f:
        cfg = yaml.safe_load(f)
    assert cfg['model_name'] == 'cnn1d_random'
    assert cfg['architecture'] == 'cnn1d'
    assert cfg['input_shape'] == [128, 9]
    assert cfg['num_classes'] == 8

def test_gitignore_ignores_venv():
    """Check .gitignore properly ignores .venv-tflite."""
    with open('.gitignore') as f:
        content = f.read()
    assert '.venv-tflite/' in content, ".venv-tflite/ should be in .gitignore"

def test_gitignore_ignores_artifacts():
    """Check .gitignore ignores artifacts/."""
    with open('.gitignore') as f:
        content = f.read()
    assert 'artifacts/' in content, "artifacts/ should be in .gitignore"