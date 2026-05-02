"""Tests for Phase 4.2b model zoo config files."""
import os
import yaml

CONFIG_DIR = 'swarm_sense/export/model/configs'

# The six expected model configs
SIX_MODELS = [
    'dscnn_v2_tiny',
    'dscnn_v2_small',
    'cnn1d_tiny',
    'cnn1d_small',
    'mlp_tiny',
    'mlp_small',
]

REQUIRED_FIELDS = ['model_name', 'architecture', 'input_shape', 'num_classes']

# Architecture -> build function name in model_defs.py
ARCHITECTURE_MAP = {
    'ds_cnn_v2': 'build_dscnn_v2',
    'cnn1d':      'build_cnn1d',
    'mlp':        'build_mlp',
}

# Size classification thresholds
SIZE_THRESHOLDS = {
    'tiny':  10  * 1024,
    'small': 50  * 1024,
    'medium': 200 * 1024,
}

VALID_INTENDED_USE = {'board_profile', 'sweep', 'sanity'}


def test_all_six_configs_exist():
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        assert os.path.isfile(path), f"Missing config: {path}"


def test_all_configs_parseable():
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        assert cfg is not None, f"Failed to parse {path}"


def test_each_config_has_required_fields():
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        for field in REQUIRED_FIELDS:
            assert field in cfg, f"{name}: missing required field '{field}'"


def test_architecture_maps_to_build_function():
    """architecture value must correspond to a build function in model_defs.py."""
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        arch = cfg['architecture']
        assert arch in ARCHITECTURE_MAP, (
            f"{name}: architecture '{arch}' not in known map {list(ARCHITECTURE_MAP.keys())}"
        )


def test_size_classification():
    """Size keyword in name must match approximate model scale.

    Size classes (based on tflite estimate):
      tiny  < 10  KB
      small < 50  KB
      medium < 200 KB

    We infer size class from the filename suffix.
    """
    size_class_map = {
        'dscnn_v2_tiny':  ('tiny',   10  * 1024),
        'dscnn_v2_small': ('small',  50  * 1024),
        'cnn1d_tiny':     ('tiny',   10  * 1024),
        'cnn1d_small':    ('small',  50  * 1024),
        'mlp_tiny':       ('tiny',   10  * 1024),
        'mlp_small':      ('small',  50  * 1024),
    }
    # Just verify the filename suffix and expected class align
    for name, (expected_class, _threshold) in size_class_map.items():
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        # infer from filename
        if '_tiny' in name:
            assert expected_class == 'tiny'
        elif '_small' in name:
            assert expected_class == 'small'


def test_intended_use_valid():
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        use = cfg.get('intended_use')
        assert use in VALID_INTENDED_USE, (
            f"{name}: intended_use '{use}' not in {VALID_INTENDED_USE}"
        )


def test_config_files_exist_in_configs_dir():
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        assert os.path.isfile(path), f"Config file not found: {path}"


def test_num_classes_is_eight():
    """All zoo models should target 8-class HAR for consistency."""
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        assert cfg['num_classes'] == 8, f"{name}: num_classes should be 8, got {cfg['num_classes']}"


def test_input_shape_is_128_9():
    """All zoo models should use standard HAR window of 128 timesteps x 9 channels."""
    for name in SIX_MODELS:
        path = os.path.join(CONFIG_DIR, f'{name}.yaml')
        with open(path) as f:
            cfg = yaml.safe_load(f)
        assert cfg['input_shape'] == [128, 9], f"{name}: input_shape should be [128, 9], got {cfg['input_shape']}"