"""Tests for C array generation on fake binary."""
import os
import json
import subprocess
import tempfile

def test_c_array_script_on_fake_binary():
    """generate_c_array.py works on a tiny fake binary."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_model = os.path.join(tmpdir, 'fake.tflite')
        out_dir = os.path.join(tmpdir, 'out')

        with open(fake_model, 'wb') as f:
            f.write(b'FAKE_TFLITE_BINARY_DATA_12345')

        result = subprocess.run(
            ['python', 'swarm_sense/export/model/generate_c_array.py',
             '--model', fake_model, '--out', out_dir, '--name', 'fake'],
            capture_output=True,
            text=True
        )

        assert result.returncode == 0, f"Script failed: {result.stderr}"
        assert os.path.isfile(os.path.join(out_dir, 'model_data.h'))
        assert os.path.isfile(os.path.join(out_dir, 'model_data.cc'))

        meta_path = os.path.join(out_dir, 'metadata.json')
        assert os.path.isfile(meta_path)
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta['status'] == 'success'
        assert meta['model_name'] == 'fake'
        assert meta['size_bytes'] == 29  # len(b'FAKE_TFLITE_BINARY_DATA_12345')
        assert 'sha256' in meta