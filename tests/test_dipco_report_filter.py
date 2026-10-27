from pathlib import Path
import importlib.util
import numpy as np
import pytest
import sys
from autorole.data.timeline_wire import decode_packets

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data'))
spec=importlib.util.spec_from_file_location('runner',ROOT/'scripts/data/check_dipco_report_filter.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

def test_old_fit_requires_exact_180_prefix_training():
 good={'complete':True,'all_optimization_certified':True,'training_unique_ticks':180,'models':[{'profile':'band_linear'},{'profile':'cheap_rbf'}]};runner.validate_old_fit(good)
 with pytest.raises(ValueError):runner.validate_old_fit(dict(good,training_unique_ticks=181))

def test_calibration_uses_first_half_only_under_tail_poisoning():
 y=np.arange(360)%3;reports=np.tile(np.array([0,1,2]),(360,1));first=runner.calibrate_prefix(y,reports);poison=reports.copy();poison[180:]=2;y_poison=y.copy();y_poison[180:]=1;second=runner.calibrate_prefix(y_poison,poison)
 assert np.array_equal(first['transition_counts'],second['transition_counts']) and np.array_equal(first['emission_counts'],second['emission_counts'])

def test_wire_packets_use_absolute_ticks_and_reject_bad_hard_classes():
 hard=np.tile(np.array([0,1,2],dtype=np.uint8),(360,1));wire=runner.wire_packets(hard)
 assert wire[0,2].tobytes()==b'\x02\x00\x00\x02' and wire[359,1,1:3].tobytes()==(359).to_bytes(2,'little')
 assert np.array_equal(decode_packets(wire,'hard_class',1).argmax(2),hard)
 corrupt=wire.copy();corrupt[0,0,0]=2
 with pytest.raises(ValueError):decode_packets(corrupt,'hard_class',1)
 with pytest.raises(ValueError):runner.wire_packets(np.zeros((360,3),dtype=np.uint8)+3)

def test_gate_requires_both_families_nll_and_f1_conditions():
 good={k:{'mean_latest_NLL_nats':1.,'mean_filter_NLL_nats':.98,'mean_latest_macroF1':.5,'mean_filter_macroF1':.5} for k in ('band_linear','cheap_rbf')}
 assert runner.baseline_gate(good)
 bad=dict(good);bad['cheap_rbf']=dict(good['cheap_rbf'],mean_filter_NLL_nats=.995)
 assert not runner.baseline_gate(bad)
 sacrifice=dict(good);sacrifice['band_linear']=dict(good['band_linear'],mean_filter_macroF1=.49)
 assert not runner.baseline_gate(sacrifice)
 assert not runner.baseline_gate({'band_linear':good['band_linear']})
