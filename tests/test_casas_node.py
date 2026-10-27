"""Synthetic host-C parity checks for the integer CASAS node reference."""
from __future__ import annotations
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def _headers(folder,bad=False):
 w='-128' if bad else '0'
 (folder/'model.h').write_text('#include <stdint.h>\n#define MODEL_DIM 37\n#define MODEL_CLASSES 11\nstatic const int8_t MODEL_WEIGHTS[11][37]={{'+w+'}};\nstatic const int32_t MODEL_BIAS[11]={0};\n')
 arrays='\n'.join('static const int8_t lut%d[%d]={0};'%(i,32 if i<4 else 1024 if i<6 else 2) for i in range(37))
 entries=', '.join('lut%d'%i for i in range(37))
 (folder/'frontend.h').write_text('#include <stdint.h>\n#define FRONTEND_USE_HISTORY 1\n#define SOURCE_TICK_OFFSET 43u\nstatic const uint32_t FRONTEND_LIMITS[6]={31,31,30,30,1023,1023};\n%s\nstatic const int8_t *const INPUT_LUTS[37]={%s};\n'%(arrays,entries))
def _frame(rows):return b''.join(int(v).to_bytes(2,'little') for row in rows for pair in row for v in pair)
def test_synthetic_c11_compile_reset_escape_tie_and_partial(tmp_path):
 _headers(tmp_path);exe=tmp_path/'node';subprocess.run(['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),str(ROOT/'src/autorole/models/casas_node.c'),'-o',str(exe)],check=True,timeout=10)
 zero=[(0,0)]*31;full=zero.copy();full[24]=(65535,0);run=subprocess.run([str(exe)],input=_frame([full,zero]),stdout=subprocess.PIPE,check=True,timeout=10)
 assert len(run.stdout)==4*62+10+3*6 and run.stdout[0]==24
 assert subprocess.run([str(exe)],input=b'\0',stdout=subprocess.PIPE,timeout=10).returncode!=0
def test_invalid_negative_weight_rejected_before_input(tmp_path):
 _headers(tmp_path,True);exe=tmp_path/'node';subprocess.run(['gcc','-std=c11','-O2','-I',str(tmp_path),str(ROOT/'src/autorole/models/casas_node.c'),'-o',str(exe)],check=True,timeout=10)
 assert subprocess.run([str(exe)],input=b'',stdout=subprocess.PIPE,timeout=10).returncode==2
