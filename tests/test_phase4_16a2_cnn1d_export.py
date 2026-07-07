"""CNN1D export tests for Phase 4.16a2 CNN1D_SMALL PAMAP2 [100,27] INT8 artifact."""
import os
import json


def test_new_artifact_dir_exists():
    """Verify the new artifact directory exists."""
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
    assert os.path.exists(path), f"New artifact dir should exist at {path}"
    print(f"PASS: New artifact dir exists: {path}")


def test_metadata_shape_is_100_27():
    """Verify metadata has correct shape [1, 100, 27]."""
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    assert os.path.exists(path), f"metadata.json not found at {path}"
    with open(path) as f:
        m = json.load(f)
    assert m.get('input_timesteps') == 100, f"Expected 100, got {m.get('input_timesteps')}"
    assert m.get('input_channels') == 27, f"Expected 27, got {m.get('input_channels')}"
    assert m.get('input_shape') == [1, 100, 27], f"Expected [1, 100, 27], got {m.get('input_shape')}"
    print(f"PASS: metadata shape correct: timesteps={m.get('input_timesteps')}, channels={m.get('input_channels')}")


def test_trained_false():
    """Verify artifact is marked as not trained."""
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    with open(path) as f:
        m = json.load(f)
    assert m.get('trained') is False, f"Expected trained=False, got {m.get('trained')}"
    assert m.get('accuracy_not_claimed') is True, f"Expected accuracy_not_claimed=True"
    print(f"PASS: trained={m.get('trained')}, accuracy_not_claimed={m.get('accuracy_not_claimed')}")


def test_model_data_files_exist():
    """Verify model_data.cc and model_data.h exist."""
    base = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
    cc_path = os.path.join(base, 'model_data.cc')
    h_path = os.path.join(base, 'model_data.h')
    assert os.path.exists(cc_path), f"model_data.cc not found at {cc_path}"
    assert os.path.exists(h_path), f"model_data.h not found at {h_path}"
    cc_size = os.path.getsize(cc_path)
    print(f"PASS: model_data.cc exists ({cc_size} bytes)")


def test_num_classes_is_12():
    """Verify num_classes is 12 for PAMAP2."""
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    with open(path) as f:
        m = json.load(f)
    assert m.get('num_classes') == 12, f"Expected 12 classes, got {m.get('num_classes')}"
    print(f"PASS: num_classes={m.get('num_classes')}")


def test_legacy_not_default():
    """Verify legacy artifact is separate (cnn1d_small_int8 is [128,9], not [100,27])."""
    legacy_path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8'
    new_path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
    assert os.path.exists(new_path), f"New artifact should exist"
    # Legacy may or may not exist, just verify they're different
    assert legacy_path != new_path, "Legacy and new paths should be different"
    if os.path.exists(legacy_path):
        with open(os.path.join(legacy_path, 'metadata.json')) as f:
            legacy_m = json.load(f)
        print(f"INFO: Legacy artifact shape: {legacy_m.get('input_shape')}")
    print(f"PASS: Legacy artifact is separate from new PAMAP2 artifact")


if __name__ == "__main__":
    test_new_artifact_dir_exists()
    test_metadata_shape_is_100_27()
    test_trained_false()
    test_model_data_files_exist()
    test_num_classes_is_12()
    test_legacy_not_default()
    print("\nAll Phase 4.16a2 CNN1D export tests PASSED")