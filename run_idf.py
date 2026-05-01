import os
import sys

# Remove MSYS/MINGW env vars that block idf.py
for key in list(os.environ.keys()):
    if 'MSYS' in key or 'MINGW' in key.upper():
        del os.environ[key]

os.environ['IDF_PATH'] = r'C:\ProgramData\esp\v6.0.1\esp-idf'
os.environ['IDF_PYTHON_ENV_PATH'] = r'C:\Users\grwn\.espressif\python_env\idf6.0_py3.11_env'
os.environ['IDF_TOOLS_PATH'] = r'C:\Users\grwn\.espressif'
os.environ['ESP_IDF_VERSION'] = '6.0.1'

# Add ESP-IDF tools to PATH (cmake, ninja, xtensa toolchain)
tools_bin = r'C:\Users\grwn\.espressif\tools'
os.environ['PATH'] = os.pathsep.join([
    tools_bin + r'\cmake\4.0.3\bin',
    tools_bin + r'\ninja\1.12.1',
    tools_bin + r'\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin',
    os.environ.get('PATH', '')
])

sys.path.insert(0, os.path.join(os.environ['IDF_PATH'], 'tools'))
sys.argv = ['idf.py'] + sys.argv[1:]

from idf import main
main()
