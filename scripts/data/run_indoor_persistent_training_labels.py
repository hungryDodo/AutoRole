#!/usr/bin/env python3
"""Train/calibration labels with separate assignment and consequence horizons."""
import yaml
from run_indoor_local_timing import ROOT, load_config as load_timing
from run_indoor_local_window_opportunity import main as run
from run_indoor_persistent_opportunity import panel

CONFIG = ROOT / 'configs/tasks/indoor_persistent_training_labels.yaml'


def load_config():
    raw = CONFIG.read_bytes()
    cfg = yaml.safe_load(raw)
    expected = dict(segment_start=0, segment_steps=859, horizon=52, assignment_steps=26,
        cycles=list(range(1, 18, 2))+[21, 23, 25, 27], fit_cycles=list(range(1, 18, 2)),
        sourcefree_cycles=[1], capture_decision_state=True, sourcefree_geometry='retained_parent')
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('training label design changed')
    tc, pc, base, snapshots = load_timing()
    snapshots[CONFIG] = raw
    return cfg, tc, pc, base, snapshots


def main(argv=None):
    return run(argv, design_loader=load_config, evaluator=panel)


if __name__ == '__main__':
    raise SystemExit(main())
