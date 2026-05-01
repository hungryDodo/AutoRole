"""Tests for Phase 4.1 profiler Kconfig."""
import os

def test_profiler_kconfig_exists():
    assert os.path.isfile(
        'firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild'
    )

def test_kconfig_has_use_tflm():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild') as f:
        content = f.read()
    assert 'USE_TFLM' in content

def test_kconfig_has_arena_bytes():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild') as f:
        content = f.read()
    assert 'ARENA' in content or 'arena' in content

def test_kconfig_has_model_selection():
    with open('firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild') as f:
        content = f.read()
    assert 'CNN1D' in content or 'MLP' in content or 'DSCNN' in content