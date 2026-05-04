"""Test trained artifact."""
import os, json

def test_metadata_trained_true():
    meta = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    assert os.path.exists(meta), "metadata.json should exist"
    with open(meta) as f:
        m = json.load(f)
    assert m.get('trained') == True, f"Expected trained=True, got {m.get('trained')}"
    print(f"trained={m['trained']}, val_f1={m.get('val_f1')}")

def test_shape_100_27():
    meta = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    with open(meta) as f:
        m = json.load(f)
    assert m['input_timesteps'] == 100
    assert m['input_channels'] == 27
    print(f"shape: [{m['input_timesteps']}, {m['input_channels']}]")

def test_model_data_exists():
    cc = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/model_data.cc'
    h = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/model_data.h'
    assert os.path.exists(cc), "model_data.cc should exist"
    assert os.path.exists(h), "model_data.h should exist"
    size = os.path.getsize(cc)
    print(f"model_data.cc: {size} bytes")

if __name__ == "__main__":
    test_metadata_trained_true()
    test_shape_100_27()
    test_model_data_exists()
    print("Trained artifact tests PASS")