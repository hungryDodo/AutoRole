#!/usr/bin/env python3
"""Matched-dimensional candidate-state interaction ablation."""
import yaml
from audit_indoor_exchange_static import ROOT, main as run
from run_indoor_persistent_reference import analyze as fit

CONFIG = ROOT/'configs/tasks/indoor_persistent_conditioning.yaml'


def analyze(parent):
    cfg = yaml.safe_load(CONFIG.read_bytes())
    return {mode:fit(parent,dict(cfg,feature_mode=mode)) for mode in cfg['modes']}


def main(argv=None):
    return run(argv,config=CONFIG,evaluator=analyze)


if __name__ == '__main__':raise SystemExit(main())
