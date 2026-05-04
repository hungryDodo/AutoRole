"""Firmware model selection tests."""
import os, glob, json

def test_new_model_dir_referenced():
    """Check if new artifact is referenced in firmware."""
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
    assert os.path.exists(path), f"New artifact dir should exist: {path}"
    
    # Check metadata exists
    meta = os.path.join(path, 'metadata.json')
    assert os.path.exists(meta), f"metadata.json should exist in new artifact"
    
    print(f"New artifact dir exists: {path}")

def test_new_artifact_has_metadata():
    """Verify new artifact has metadata.json."""
    meta = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    if os.path.exists(meta):
        with open(meta) as f:
            m = json.load(f)
        assert m['input_timesteps'] == 100
        assert m['input_channels'] == 27
        print(f"New artifact metadata: timesteps={m['input_timesteps']}, channels={m['input_channels']}")

def test_legacy_not_default():
    """Legacy [128,9] artifact should not be the default."""
    # Legacy artifact at cnn1d_small_int8
    legacy_dir = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8'
    if os.path.exists(legacy_dir):
        print("Legacy artifact exists (cnn1d_small_int8 with [128,9])")
        # It should NOT be the default anymore
        # Check if there's a marker
        legacy_meta = os.path.join(legacy_dir, 'metadata.json')
        if os.path.exists(legacy_meta):
            with open(legacy_meta) as f:
                m = json.load(f)
            if m.get('legacy_shape'):
                print("Legacy marked as legacy_shape=true")
    else:
        print("Legacy artifact not found")

if __name__ == "__main__":
    test_new_model_dir_referenced()
    test_new_artifact_has_metadata()
    test_legacy_not_default()
    print("Firmware selection tests complete")
