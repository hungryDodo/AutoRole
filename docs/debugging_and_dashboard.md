# Debugging and dashboard plan

## Terminal monitor

Python simulation supports a Rich table monitor:

```bash
python scripts/run_sim.py --config configs/default.yaml --steps 10 --monitor rich
```

This displays node ID, position, role, and belief similar to a lightweight `nvidia-smi` for the swarm.

## Hardware dashboard

The first dashboard should be terminal-based, not a full front end:

- PC receives optional telemetry packets or serial logs.
- It renders node positions, role colors, belief values, and edge activity.
- Telemetry is disabled during final power measurements.

## Log categories

1. Algorithm messages: counted in paper communication cost.
2. Debug telemetry: not counted; disabled in release.
3. Offline logs: dumped after experiment.

## Suggested log record

```text
timestamp,node_id,seq,role,belief,neighbor_count,rx_count,tx_count,error_code
```

## Failure demos

For qualitative demos, manually disable a node/link and show:

- role redistribution,
- relay replacement,
- event belief recovery,
- recovery time.
