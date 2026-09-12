#!/usr/bin/env python3
"""Nested common-path convergence check; no seed or sample-count selection."""
import yaml
from run_indoor_predictive_assignment import ROOT,load_config as load_base,panel,_sha
from run_indoor_local_window_opportunity import main as run

CONFIG=ROOT/'configs/tasks/indoor_predictive_convergence.yaml'


def load_config():
    cfg,tc,pc,base,snapshots=load_base()
    raw=CONFIG.read_bytes();overlay=yaml.safe_load(raw)
    if overlay['draws']!=16 or overlay['prefix_draws']!=[4,8,16] or overlay['batched'] is not True:
        raise ValueError('convergence design changed')
    cfg.update(overlay);snapshots[CONFIG]=raw
    if _sha(ROOT/cfg['prefix_parent'])!=cfg['prefix_parent_sha256']:raise ValueError('original pilot changed')
    return cfg,tc,pc,base,snapshots


def main(argv=None):return run(argv,design_loader=load_config,evaluator=panel)


if __name__=='__main__':raise SystemExit(main())
