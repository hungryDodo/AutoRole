"""Firmware integration tests."""
import os

def test_cmake_has_pamap2_int8():
    path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt'
    with open(path) as f:
        content = f.read()
    assert 'CNN1D_SMALL_PAMAP2_INT8' in content, "CNN1D_SMALL_PAMAP2_INT8 not in CMakeLists.txt"
    print("CNN1D_SMALL_PAMAP2_INT8 in CMakeLists.txt OK")

def test_model_data_has_tflite():
    dir_path = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8'
    assert os.path.exists(os.path.join(dir_path, 'model.tflite')), "model.tflite not found"
    assert os.path.exists(os.path.join(dir_path, 'metadata.json')), "metadata.json not found"
    assert os.path.exists(os.path.join(dir_path, 'model_data.cc')), "model_data.cc not found"
    print("All required files exist in artifact directory")

def test_metadata_has_required_fields():
    import json
    meta = '/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json'
    with open(meta) as f:
        m = json.load(f)
    assert m.get('trained') == True, "trained should be True"
    assert m.get('not_state_dict') == True, "not_state_dict should be True"
    assert m.get('artifact_format') == 'tflite_flatbuffer', "artifact_format should be tflite_flatbuffer"
    print(f"Metadata OK: trained={m['trained']}, format={m['artifact_format']}")

if __name__ == "__main__":
    test_cmake_has_pamap2_int8()
    test_model_data_has_tflite()
    test_metadata_has_required_fields()
    print("Firmware integration tests PASS")
