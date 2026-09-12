#!/usr/bin/env python3
"""Bounded, illegal offline reporter-exchange opportunity on frozen decoders."""
from run_indoor_local_window_opportunity import main as run, load_timing
from run_indoor_local_timing import ROOT, schedules

CONFIG = ROOT / 'configs/tasks/indoor_reporter_exchange.yaml'


def load_config():
    import yaml
    content = CONFIG.read_bytes()
    cfg = yaml.safe_load(content)
    expected = dict(id='indoor_reporter_exchange_v1', segment_start=1718, segment_steps=105,
                    cycles=[1, 2], sample_steps=[27, 40, 53, 66], horizon=8,
                    arms=['static_pair', 'periodic_staggered'], maximum_projection_seconds=120)
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('reporter exchange design changed')
    tc, pc, base, snapshots = load_timing()
    snapshots[CONFIG] = content
    return cfg, tc, pc, base, snapshots


def collect(values, actions, mesh, model, cfg, tc, *, adjacent_only=False, include_features=False):
    import numpy as np
    import torch
    from autorole.data.local_action_utility import reporter_exchange_losses, report_schedule_feasible
    from autorole.data.local_receipt_history import LocalReceiptHistory
    from autorole.data.local_set_decoder import snapshot_batch
    from autorole.data.local_control_loop import run_local_control
    from run_indoor_local_control import static_policies
    steps, nodes, channels = values.shape
    graph = np.array([[s != r and s in mesh.nodes_within_hops(r, 1)
                       for s in range(nodes)] for r in range(nodes)], bool)
    budget = dict(credit_period=13, credit_refill=3, credit_capacity=tc['credit_capacity'])
    # Independent schedule engine supplies the unchanged baseline snapshots.
    replay = run_local_control(values, static_policies(actions), mesh, **budget)
    histories = [LocalReceiptHistory(channels, nodes - 1) for _ in range(nodes)]
    def predict(rows):
        with torch.no_grad(): return model(snapshot_batch(rows, channels, nodes - 1))[0].numpy()
    rows = []
    for t in range(steps):
        if t in cfg['sample_steps']:
            end = t + cfg['horizon']
            if end > steps: raise ValueError('incomplete horizon')
            masks, feasible, losses = reporter_exchange_losses(histories, t, values[t:end],
                actions[t:end], graph, predict, preceding_actions=actions[:t],
                adjacent_only=adjacent_only, **budget)
            reference = np.array([(predict([replay.snapshots[n][i] for n in range(nodes)])
                                   - values[i]) ** 2 for i in range(t, end)])
            np.testing.assert_array_equal(losses[0], reference)
            switches = []
            for index, mask in enumerate(masks):
                branch = actions.copy(); branch[t] = mask
                feasible[index] &= report_schedule_feasible(branch, **budget)
                # Sense and report change together; listen tape remains fixed.
                switches.append(int(2 * (np.count_nonzero(branch[1:] != branch[:-1])
                                         - np.count_nonzero(actions[1:] != actions[:-1]))))
            if not feasible[0]: raise ValueError('baseline full continuation infeasible')
            means = [float(loss.mean()) if valid else None for loss, valid in zip(losses, feasible)]
            eligible = np.flatnonzero(feasible)
            best = int(eligible[np.argmin([means[i] for i in eligible])])
            counts = [(int(mask.sum()), int((graph & mask).sum())) for mask in masks]
            if any(count != counts[0] for count in counts): raise ValueError('logical costs changed')
            rows.append(dict(step=t, masks=masks.tolist(), feasible=feasible.tolist(),
                cumulative_mse=means, losses=[loss.tolist() if valid else None
                                             for loss, valid in zip(losses, feasible)],
                best_candidate=best, absolute_gain=means[0]-means[best],
                switching_delta=switches, report_receive_counts=counts,
                baseline_exact_control_replay=True))
            if include_features:
                from autorole.data.local_risk import risk_features
                rows[-1]['node_features'] = [risk_features(h.decision_view(t)).tolist() for h in histories]
        for receiver, history in enumerate(histories):
            history.advance(t, values[t, receiver] if actions[t, receiver] else None,
                [] if t == 0 else [(int(s), values[t, s])
                                   for s in np.flatnonzero(graph[receiver] & actions[t])])
    if len(rows) != len(cfg['sample_steps']): raise ValueError('missing prescribed samples')
    baseline = float(np.mean([r['cumulative_mse'][0] for r in rows]))
    gain = float(np.mean([r['absolute_gain'] for r in rows]))
    if not np.isfinite(baseline) or baseline <= 0: raise ValueError('invalid baseline loss')
    return dict(samples=rows, count=len(rows), baseline_mean=baseline,
                mean_absolute_gain=gain, relative_gain_percent=100*gain/baseline,
                candidate_count=sum(len(r['masks']) for r in rows),
                feasible_count=sum(sum(r['feasible']) for r in rows))


def panel(values, mesh, models, cfg, tc, pc):
    result = {}
    for seed in pc['roster_seeds']:
        tapes = schedules(len(values), seed, pc, tc)
        for arm in cfg['arms']:
            for name, model in models.items():
                if '_peer_' in name:
                    result[f'{seed}_{arm}_{name}'] = collect(values, tapes[arm], mesh, model, cfg, tc)
    if len(result) != 8: raise ValueError('eight frozen arm/roster/decoder panels required')
    return result


def main(argv=None):
    return run(argv, design_loader=load_config, evaluator=panel)


if __name__ == '__main__': raise SystemExit(main())
