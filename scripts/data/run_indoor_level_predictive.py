#!/usr/bin/env python3
"""Train-centered level dynamics pilot on the frozen predictive planning task."""
import yaml
from run_indoor_predictive_convergence import load_config as load_parent
from run_indoor_predictive_assignment import ROOT,panel,_sha
from run_indoor_local_window_opportunity import main as run

CONFIG=ROOT/'configs/tasks/indoor_level_predictive.yaml'


def load_config():
    cfg,tc,pc,base,snapshots=load_parent()
    raw=CONFIG.read_bytes();overlay=yaml.safe_load(raw)
    if overlay['dynamics_model']!='level_ar2':raise ValueError('level design changed')
    if _sha(ROOT/overlay['comparator_result'])!=overlay['comparator_sha256']:
        raise ValueError('retained increment comparator changed')
    cfg.update(overlay);snapshots[CONFIG]=raw
    return cfg,tc,pc,base,snapshots


if __name__=='__main__':raise SystemExit(run(design_loader=load_config,evaluator=panel))
