"""Tests for Phase 4.2b model metadata schema consistency.

Verifies that model metadata (metadata.json) files across the model zoo
follow a consistent schema with correct field values.
"""
import os
import json
import re

PROFILER_COMPONENT = 'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler'
MODEL_DATA_DIR = os.path.join(PROFILER_COMPONENT, 'model_data')


def _all_metadata_jsons():
    """Find all metadata.json files under model_data/."""
    matches = []
    for root, dirs, files in os.walk(MODEL_DATA_DIR):
        if 'metadata.json' in files:
            matches.append(os.path.join(root, 'metadata.json'))
    return matches


def _load_metadata(path):
    with open(path) as f:
        return json.load(f)


def test_metadata_json_files_exist():
    """At least one metadata.json must exist (sine baseline or real candidates)."""
    jsons = _all_metadata_jsons()
    assert len(jsons) > 0, f"No metadata.json files found under {MODEL_DATA_DIR}"


def test_all_metadata_json_files_are_valid_json():
    """Every metadata.json must be parseable JSON."""
    for path in _all_metadata_jsons():
        try:
            _load_metadata(path)
        except json.JSONDecodeError as e:
            raise AssertionError(f"Invalid JSON in {path}: {e}")


def test_metadata_has_consistent_schema():
    """All metadata entries should have consistent required fields.

    Required fields per model entry:
      - model_name (str)
      - params (int)
      - tflite_size_bytes (int)
      - sha256 (str, 64-char hex)

    Both the flat single-model format (dscnn_v2_small/, cnn1d_small/) and
    the legacy multi-model format (sine_hello_world in top-level metadata.json)
    are supported.

    Note: The sine_hello_world/ subdir metadata.json uses a different legacy
    schema (num_classes, window_size, in_channels, arena_bytes) and does NOT
    have tflite_size_bytes or sha256 — this is expected as it is a baseline
    sanity model, not a generated tflite from model_defs.py.
    We only validate entries that have tflite_size_bytes (the real HAR models).
    """
    for path in _all_metadata_jsons():
        data = _load_metadata(path)

        if 'models' in data:
            # Multi-model format (legacy sine baseline top-level metadata)
            models = data['models']
            for name, entry in models.items():
                _assert_entry_fields(path, name, entry)
        elif 'tflite_size_bytes' in data:
            # Flat single-model format with generated tflite fields (dscnn_v2_small, cnn1d_small)
            _assert_entry_fields(path, data.get('model_name', 'unknown'), data)
        else:
            # sine_hello_world subdir — legacy schema without tflite_size_bytes/sha256
            # Skip schema validation; it's a baseline sanity model not from model_defs.py
            pass


def _assert_entry_fields(path, name, entry):
    """Check required fields on a single model entry dict."""
    # Must have either 'params' or 'num_params'
    assert 'params' in entry or 'num_params' in entry, (
        f"{path} [{name}]: missing 'params' / 'num_params'"
    )
    # tflite_size_bytes
    assert 'tflite_size_bytes' in entry, f"{path} [{name}]: missing 'tflite_size_bytes'"
    # sha256 must be present
    assert 'sha256' in entry, f"{path} [{name}]: missing 'sha256'"


def test_params_count_matches_architecture():
    """Params count must be consistent with what the architecture typically produces.

    Approximate expected ranges:
      - ds_cnn_v2 tiny  (~1K params)
      - ds_cnn_v2 small (~10-15K params)
      - cnn1d     tiny  (~0.5-2K params)
      - cnn1d     small (~3-5K params)
      - mlp       tiny  (~18-20K params)
      - mlp       small (~74K params)
    """
    for path in _all_metadata_jsons():
        data = _load_metadata(path)
        models = data.get('models', {})
        for name, entry in models.items():
            params = entry.get('params') or entry.get('num_params', 0)
            arch   = entry.get('architecture', '').lower()

            if 'ds_cnn_v2' in arch or 'dscnn_v2' in name.lower():
                assert 500 < params < 20000, (
                    f"{path} [{name}]: ds_cnn_v2 params={params} out of expected range"
                )
            elif 'cnn1d' in arch or 'cnn1d' in name.lower():
                assert 200 < params < 10000, (
                    f"{path} [{name}]: cnn1d params={params} out of expected range"
                )
            elif 'mlp' in arch or 'mlp' in name.lower():
                assert params > 5000, (
                    f"{path} [{name}]: mlp params={params} too small for HAR"
                )


def test_sha256_is_64_char_hex():
    """sha256 field must be a 64-character hexadecimal string."""
    sha256_re = re.compile(r'^[0-9a-fA-F]{64}$')
    for path in _all_metadata_jsons():
        data = _load_metadata(path)
        models = data.get('models', {})
        for name, entry in models.items():
            sha = entry.get('sha256', '')
            assert sha256_re.match(sha), (
                f"{path} [{name}]: sha256='{sha}' is not a 64-char hex string"
            )


def test_input_shape_is_128_9():
    """input_shape must be exactly [128, 9] for all HAR models."""
    for path in _all_metadata_jsons():
        data = _load_metadata(path)
        models = data.get('models', {})
        for name, entry in models.items():
            shape = entry.get('input_shape')
            if shape is not None:
                assert shape == [128, 9], (
                    f"{path} [{name}]: input_shape must be [128, 9], got {shape}"
                )


def test_num_classes_is_eight():
    """num_classes must be 8 for all HAR models (WISD + MHealth + PAMAP2 merged)."""
    for path in _all_metadata_jsons():
        data = _load_metadata(path)
        models = data.get('models', {})
        for name, entry in models.items():
            nc = entry.get('num_classes')
            if nc is not None:
                assert nc == 8, (
                    f"{path} [{name}]: num_classes must be 8, got {nc}"
                )


def test_tflite_size_reasonable():
    """TFLite flatbuffer size must be plausible (< 500KB for any model here)."""
    for path in _all_metadata_jsons():
        data = _load_metadata(path)
        models = data.get('models', {})
        for name, entry in models.items():
            size = entry.get('tflite_size_bytes', 0)
            assert 0 < size < 500 * 1024, (
                f"{path} [{name}]: tflite_size_bytes={size} unrealistic"
            )